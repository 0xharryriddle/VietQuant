"""Bounded tabular Q-learning for the optional synthetic Gymnasium environment.

This is an educational offline experiment, not a production training system or
proof of market profitability. Training and evaluation use caller-provided tapes.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import numpy as np

from vietquant.market.profile import MarketProfile, _decimal
from vietquant.rl.gym import QuoteGymEnv

State = tuple[int, int]


def _state(observation: np.ndarray, previous_price: float | None) -> State:
    trend = 0 if previous_price is None else int(np.sign(observation[0] - previous_price))
    return trend, int(observation[2] > 0)


def _allowed_tape_boundary(config: dict[str, Any], index: int) -> datetime:
    """Read one validated quote timestamp and normalize it to UTC."""
    return datetime.fromisoformat(config["quotes"][index]["at"]).astimezone(UTC)


def _run_episode(
    factory: Callable[[], QuoteGymEnv],
    table: dict[State, np.ndarray],
    rng: np.random.Generator,
    *,
    learning: bool,
    epsilon: float,
    alpha: float,
    gamma: float,
    seed: int,
) -> dict[str, Any]:
    env = factory()
    try:
        observation, info = env.reset(seed=seed)
        previous_price: float | None = None
        total_reward = 0.0
        actions = []
        while True:
            state = _state(observation, previous_price)
            values = table.get(state)
            if values is None:
                values = np.zeros(3, dtype=np.float64)
                if learning:
                    table[state] = values
            valid = np.flatnonzero(info["action_mask"])
            if learning and rng.random() < epsilon:
                action = int(rng.choice(valid))
            else:
                action = int(valid[np.argmax(values[valid])])
            next_observation, reward, terminated, truncated, next_info = env.step(action)
            if learning:
                next_state = _state(next_observation, float(observation[0]))
                next_values = table.setdefault(next_state, np.zeros(3, dtype=np.float64))
                next_valid = np.flatnonzero(next_info["action_mask"])
                continuation = 0.0 if terminated else float(np.max(next_values[next_valid]))
                values[action] += alpha * (reward + gamma * continuation - values[action])
            actions.append(action)
            total_reward += reward
            previous_price = float(observation[0])
            observation, info = next_observation, next_info
            if terminated or truncated:
                break
        return {
            "actions": actions,
            "total_reward_float": total_reward,
            "economic_pnl_exact": info["economic_pnl"],
            "last_observed_at": info["at"],
            "terminated": terminated,
            "truncated": truncated,
        }
    finally:
        env.close()


def _require_matching_assumptions(train_config: dict[str, Any], other: dict[str, Any]) -> None:
    """Require comparable caller-declared account, cost and profile assumptions."""
    identity_fields = ("instrument", "currency")
    if any(train_config.get(key) != other.get(key) for key in identity_fields):
        raise ValueError(
            "training and evaluation tapes must use the same instrument and assumptions"
        )
    for field in ("quantity", "fee", "initial_cash", "slippage"):
        left = train_config.get(field, "0" if field == "slippage" else None)
        right = other.get(field, "0" if field == "slippage" else None)
        left_value = _decimal(left, field, positive=field == "quantity")
        right_value = _decimal(right, field, positive=field == "quantity")
        if left_value != right_value:
            if field == "slippage":
                raise ValueError("training and evaluation tapes must use the same slippage")
            raise ValueError(
                "training and evaluation tapes must use the same instrument and assumptions"
            )
    train_profile = train_config.get("profile")
    other_profile = other.get("profile")
    if (train_profile is None) != (other_profile is None):
        raise ValueError("training and evaluation tapes must declare matching profiles")
    if train_profile is not None:
        left, right = MarketProfile.from_dict(train_profile), MarketProfile.from_dict(other_profile)

        def identity(profile: MarketProfile) -> tuple[object, ...]:
            return (
                profile.name,
                profile.version,
                Decimal(profile.tick_size) if profile.tick_size is not None else None,
                Decimal(profile.lot_size) if profile.lot_size is not None else None,
            )

        if identity(left) != identity(right):
            raise ValueError("training and evaluation tapes must declare matching profiles")


def _prepare_training(
    train_config: dict[str, Any],
    test_config: dict[str, Any],
    *,
    validation_config: dict[str, Any] | None = None,
    episodes: int = 32,
    seed: int = 0,
    epsilon: float = 0.2,
    alpha: float = 0.1,
    gamma: float = 0.99,
) -> tuple[dict[str, list[str]], int, int, int, int]:
    """Validate all tapes, then return per-trial and per-test work estimates."""
    if type(episodes) is not int or not 1 <= episodes <= 1000:
        raise ValueError("episodes must be between 1 and 1000")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a 32-bit nonnegative integer")
    if any(
        type(value) not in (int, float) or not np.isfinite(value)
        for value in (epsilon, alpha, gamma)
    ):
        raise ValueError("learning parameters must be finite numbers")
    if not (0 <= epsilon <= 1 and 0 < alpha <= 1 and 0 <= gamma <= 1):
        raise ValueError("learning parameters are out of range")
    if not isinstance(train_config, dict) or not isinstance(test_config, dict):
        raise ValueError("training and test configs must be objects")
    if validation_config is not None and not isinstance(validation_config, dict):
        raise ValueError("validation config must be an object")
    _require_matching_assumptions(train_config, test_config)
    if validation_config is not None:
        _require_matching_assumptions(train_config, validation_config)

    tapes = [
        train_config,
        *([validation_config] if validation_config is not None else []),
        test_config,
    ]
    profile_warnings = {}
    for name, tape in zip(
        ("train", "validation", "test") if validation_config is not None else ("train", "test"),
        tapes,
        strict=True,
    ):
        probe = QuoteGymEnv(tape)
        try:
            profile_warnings[name] = probe.profile_warnings()
        finally:
            probe.close()
    for earlier, later in zip(tapes, tapes[1:], strict=False):
        if _allowed_tape_boundary(earlier, -1) >= _allowed_tape_boundary(later, 0):
            raise ValueError(
                "each evaluation quote tape must start strictly after the preceding tape"
            )
    trial_work = episodes * (len(train_config["quotes"]) - 1) ** 2
    test_work = (len(test_config["quotes"]) - 1) ** 2
    if validation_config is not None:
        trial_work += episodes * (len(validation_config["quotes"]) - 1) ** 2
    # Each assumed fill serializes and reparses the declared session profile.
    # Bound that cost as well as the replay-event work, before starting episodes.
    trial_profile_work = 0
    test_profile_work = 0
    for tape, runs in (
        (train_config, episodes),
        *(((validation_config, episodes),) if validation_config is not None else ()),
    ):
        profile = tape.get("profile")
        sessions = profile.get("sessions") if isinstance(profile, dict) else None
        if isinstance(sessions, list):
            trial_profile_work += runs * (2 * (len(tape["quotes"]) - 1) + 1) * len(sessions)
    profile = test_config.get("profile")
    sessions = profile.get("sessions") if isinstance(profile, dict) else None
    if isinstance(sessions, list):
        test_profile_work = (2 * (len(test_config["quotes"]) - 1) + 1) * len(sessions)
    return profile_warnings, trial_work, test_work, trial_profile_work, test_profile_work


def _require_training_budget(
    estimates: tuple[dict[str, list[str]], int, int, int, int], *, trials: int, test_runs: int
) -> None:
    _, trial_work, test_work, trial_profile_work, test_profile_work = estimates
    if trials * trial_work + test_runs * test_work > 1_000_000:
        raise ValueError("training and evaluation replay work limit exceeded")
    if trials * trial_profile_work + test_runs * test_profile_work > 1_000_000:
        raise ValueError("training profile replay work limit exceeded")


def _fit_q(
    train_config: dict[str, Any],
    validation_config: dict[str, Any] | None,
    *,
    episodes: int,
    seed: int,
    epsilon: float,
    alpha: float,
    gamma: float,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[State, np.ndarray], np.random.Generator]:
    """Fit and select one checkpoint without observing or running a test tape."""
    table: dict[State, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    training_last = None
    validation_history = []
    selected_table: dict[State, np.ndarray] | None = None
    best_pnl: Decimal | None = None
    selected_episode: int | None = None
    for index in range(episodes):
        training_last = _run_episode(
            lambda: QuoteGymEnv(train_config),
            table,
            rng,
            learning=True,
            epsilon=epsilon,
            alpha=alpha,
            gamma=gamma,
            seed=(seed + index) % 2**32,
        )
        if validation_config is not None:
            validation = _run_episode(
                lambda: QuoteGymEnv(validation_config),
                table,
                rng,
                learning=False,
                epsilon=0,
                alpha=alpha,
                gamma=gamma,
                seed=seed,
            )
            validation_history.append({"episode": index + 1, **validation})
            score = Decimal(validation["economic_pnl_exact"])
            if best_pnl is None or score > best_pnl:
                best_pnl = score
                selected_episode = index + 1
                selected_table = {state: values.copy() for state, values in table.items()}
    assert training_last is not None
    selection = (
        {
            "method": "maximum_validation_economic_pnl",
            "tie_breaker": "earliest_episode",
            "selected_episode": selected_episode,
            "validation_pnl_exact": str(best_pnl),
            "validation_history": validation_history,
        }
        if validation_config is not None
        else None
    )
    return training_last, selection, selected_table if selected_table is not None else table, rng


def train_evaluate(
    train_config: dict[str, Any],
    test_config: dict[str, Any],
    *,
    validation_config: dict[str, Any] | None = None,
    episodes: int = 32,
    seed: int = 0,
    epsilon: float = 0.2,
    alpha: float = 0.1,
    gamma: float = 0.99,
) -> dict[str, Any]:
    """Fit one Q table, select on validation if supplied, then evaluate test once."""
    estimates = _prepare_training(
        train_config,
        test_config,
        validation_config=validation_config,
        episodes=episodes,
        seed=seed,
        epsilon=epsilon,
        alpha=alpha,
        gamma=gamma,
    )
    _require_training_budget(estimates, trials=1, test_runs=1)
    profile_warnings = estimates[0]
    train_slippage = train_config.get("slippage", "0")
    train_profile = train_config.get("profile")
    test_profile = test_config.get("profile")
    training_last, selection, selected_table, rng = _fit_q(
        train_config,
        validation_config,
        episodes=episodes,
        seed=seed,
        epsilon=epsilon,
        alpha=alpha,
        gamma=gamma,
    )
    evaluation = _run_episode(
        lambda: QuoteGymEnv(test_config),
        selected_table,
        rng,
        learning=False,
        epsilon=0,
        alpha=alpha,
        gamma=gamma,
        seed=seed,
    )
    return {
        "mode": "tabular_q_learning_hypothetical_quotes",
        "config": {
            "episodes": episodes,
            "seed": seed,
            "epsilon": epsilon,
            "alpha": alpha,
            "gamma": gamma,
            "state": ["last_price_direction", "position_open"],
            "instrument": train_config["instrument"],
            "currency": train_config["currency"],
            "initial_cash": train_config["initial_cash"],
            "quantity": train_config["quantity"],
            "fee_per_fill": train_config["fee"],
            "absolute_adverse_slippage": train_slippage,
        },
        "training_last": training_last,
        "evaluation": evaluation,
        "input_tape_intervals": {
            name: {
                "start": _allowed_tape_boundary(tape, 0).isoformat(),
                "end": _allowed_tape_boundary(tape, -1).isoformat(),
            }
            for name, tape in (
                ("train", train_config),
                *((("validation", validation_config),) if validation_config is not None else ()),
                ("test", test_config),
            )
        },
        **({"selection": selection} if validation_config is not None else {}),
        **(
            {
                "profiles": {
                    "train": MarketProfile.from_dict(train_profile).to_dict(),
                    **(
                        {
                            "validation": MarketProfile.from_dict(
                                validation_config["profile"]
                            ).to_dict()
                        }
                        if validation_config is not None
                        else {}
                    ),
                    "test": MarketProfile.from_dict(test_profile).to_dict(),
                }
            }
            if train_profile is not None
            else {}
        ),
        "warnings": [
            "time-disjoint tapes are not independent evidence; do not reuse test for selection",
            "small tabular learner and immediate hypothetical fills do not prove profitability",
            "float64 policy and reward can round; exact economic P&L is reported separately",
            "checkpoints remain in memory; no multi-seed uncertainty or real-market validation",
            "matching profile declarations do not prove market or session equivalence",
            "input tape intervals can exceed the last observed quote when an episode truncates",
            *(
                f"{name}: {warning}"
                for name, warnings in profile_warnings.items()
                for warning in warnings
            ),
            *(
                ["validation is repeatedly used for checkpoint selection; it is not a final test"]
                if validation_config is not None
                else []
            ),
            *(
                ["no validation tape supplied; final training checkpoint is evaluated"]
                if validation_config is None
                else []
            ),
        ],
    }


def train_evaluate_many(
    train_config: dict[str, Any],
    test_config: dict[str, Any],
    *,
    seeds: list[int],
    validation_config: dict[str, Any] | None = None,
    episodes: int = 32,
    epsilon: float = 0.2,
    alpha: float = 0.1,
    gamma: float = 0.99,
) -> dict[str, Any]:
    """Fit independent seed trials and evaluate each frozen policy on one test tape.

    The seed list is predeclared; every independently initialized trial is
    reported. No seed is ranked or selected using its test result. The range
    summarizes seed sensitivity conditional on the same input tapes.
    """
    if (
        not isinstance(seeds, list)
        or not 1 <= len(seeds) <= 32
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seeds must contain 1 to 32 distinct 32-bit nonnegative integers")
    estimates = _prepare_training(
        train_config,
        test_config,
        validation_config=validation_config,
        episodes=episodes,
        seed=seeds[0],
        epsilon=epsilon,
        alpha=alpha,
        gamma=gamma,
    )
    _require_training_budget(estimates, trials=len(seeds), test_runs=len(seeds))

    # Freeze every policy before evaluating any test tape. The input has already
    # been validated, but no test action/reward participates in fitting or choice.
    frozen = []
    for seed in seeds:
        training, selection, table, rng = _fit_q(
            train_config,
            validation_config,
            episodes=episodes,
            seed=seed,
            epsilon=epsilon,
            alpha=alpha,
            gamma=gamma,
        )
        frozen.append((seed, training, selection, table, rng))
    trials = []
    pnl = []
    for seed, training, selection, table, rng in frozen:
        evaluation = _run_episode(
            lambda: QuoteGymEnv(test_config),
            table,
            rng,
            learning=False,
            epsilon=0,
            alpha=alpha,
            gamma=gamma,
            seed=seed,
        )
        pnl.append(Decimal(evaluation["economic_pnl_exact"]))
        trials.append(
            {
                "seed": seed,
                "training_last": training,
                **({"selection": selection} if selection is not None else {}),
                "evaluation": evaluation,
            }
        )
    named_tapes = (
        ("train", train_config),
        *((("validation", validation_config),) if validation_config is not None else ()),
        ("test", test_config),
    )
    return {
        "mode": "tabular_q_multi_seed_hypothetical_quotes",
        "config": {
            "seeds": list(seeds),
            "episodes_per_seed": episodes,
            "epsilon": epsilon,
            "alpha": alpha,
            "gamma": gamma,
            "state": ["last_price_direction", "position_open"],
            "instrument": train_config["instrument"],
            "currency": train_config["currency"],
            "initial_cash": train_config["initial_cash"],
            "quantity": train_config["quantity"],
            "fee_per_fill": train_config["fee"],
            "absolute_adverse_slippage": train_config.get("slippage", "0"),
        },
        "input_tape_intervals": {
            name: {
                "start": _allowed_tape_boundary(tape, 0).isoformat(),
                "end": _allowed_tape_boundary(tape, -1).isoformat(),
            }
            for name, tape in named_tapes
        },
        "profile_warnings": estimates[0],
        "trials": trials,
        "summary": {
            "trial_count": len(trials),
            "test_economic_pnl_min": str(min(pnl)),
            "test_economic_pnl_max": str(max(pnl)),
            "positive_test_count": sum(value > 0 for value in pnl),
            "zero_test_count": sum(value == 0 for value in pnl),
            "negative_test_count": sum(value < 0 for value in pnl),
            "scope": "seed_sensitivity_on_same_test_tape_not_independent_market_samples",
        },
        **(
            {
                "profiles": {
                    name: MarketProfile.from_dict(tape["profile"]).to_dict()
                    for name, tape in named_tapes
                }
            }
            if train_config.get("profile") is not None
            else {}
        ),
        "warnings": [
            "all policies are fit before test evaluation; do not select seeds using test results",
            "seed trials share the same tapes and are not independent market samples",
            "reported range is not a confidence interval or estimate of market uncertainty",
            "float64 policy and reward can round; exact economic P&L is reported separately",
            "small tabular learner and hypothetical fills do not establish profitability",
            "checkpoints remain in memory; no environment pin or real-market validation",
            "time-disjoint tapes do not prove independence or eliminate leakage",
            "matching profile declarations do not prove market or session equivalence",
            "input tape intervals can exceed the last observed quote when an episode truncates",
            *(
                f"{name}: {warning}"
                for name, warnings in estimates[0].items()
                for warning in warnings
            ),
            *(
                ["validation is reused for checkpoint selection and is not a final test"]
                if validation_config is not None
                else []
            ),
            *(
                ["no validation tape supplied; final training checkpoint is evaluated"]
                if validation_config is None
                else []
            ),
        ],
    }
