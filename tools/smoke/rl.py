"""Optional ``[rl]`` extra: Gymnasium adapter and tabular training from the installed wheel."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import gymnasium
import numpy as np
from gymnasium.utils.env_checker import check_env

import vietquant.rl.gym as vq_gym
from vietquant.rl.gym import QuoteGymEnv

root = Path(sys.argv[1])
scenario = json.loads((root / "examples/synthetic_episode.json").read_text())
env = QuoteGymEnv({k: v for k, v in scenario.items() if k != "actions"})
check_env(env, skip_render_check=True)
env.reset(seed=7)
_, reward, _, _, info = env.step(1)
if reward != 19 or info["economic_pnl"] != "19":
    raise SystemExit("installed optional RL adapter ledger mismatch")
env.close()
profile = {
    "name": "synthetic",
    "version": "1",
    "sessions": None,
    "coverage_start": "2025-01-01T00:00:00Z",
    "coverage_end": "2025-01-08T00:00:00Z",
    "tick_size": "3",
    "lot_size": "1",
}
config = {k: v for k, v in scenario.items() if k != "actions"}
config["profile"] = profile
env = QuoteGymEnv(config)
_, info = env.reset(seed=7)
if info["action_mask"].tolist() != [1, 0, 0]:
    raise SystemExit("installed optional RL profile action mask mismatch")
_, _, _, _, info = env.step(1)
if info["action_accepted"] or info["refusal"] != "profile_constraint":
    raise SystemExit("installed optional RL profile did not refuse invalid fill")
env.close()
cli = Path(sys.executable).with_name("vietquant")
run = subprocess.run(
    [str(cli), "train-q", str(root / "examples/synthetic_training.json")],
    capture_output=True,
    text=True,
    check=True,
)
report = json.loads(run.stdout)
if (
    report["mode"] != "tabular_q_learning_hypothetical_quotes"
    or not report["evaluation"]["terminated"]
    or report["config"]["instrument"] != "example:asset"
    or report["config"]["currency"] != "SYNTH"
    or report["selection"]["selected_episode"] != 7
    or report["selection"]["validation_pnl_exact"] != "5"
    or report["evaluation"]["actions"] != [0, 1]
):
    raise SystemExit("installed optional training smoke failed")
multi_command = [
    str(cli),
    "train-q",
    str(root / "examples/synthetic_training.json"),
    "--seeds",
    "7,0,1",
]
multi = json.loads(subprocess.run(multi_command, capture_output=True, text=True, check=True).stdout)
multi_again = json.loads(
    subprocess.run(multi_command, capture_output=True, text=True, check=True).stdout
)
denied_seeds = subprocess.run([*multi_command[:-1], "7,7"], capture_output=True, text=True)
if (
    multi != multi_again
    or [row["seed"] for row in multi["trials"]] != [7, 0, 1]
    or [row["evaluation"]["economic_pnl_exact"] for row in multi["trials"]] != ["5", "1", "5"]
    or multi["trials"][0]["selection"] != report["selection"]
    or multi["trials"][0]["evaluation"] != report["evaluation"]
    or multi["summary"]["trial_count"] != 3
    or multi["summary"]["positive_test_count"] != 3
    or multi["summary"]["test_economic_pnl_min"] != "1"
    or multi["summary"]["test_economic_pnl_max"] != "5"
    or denied_seeds.returncode != 2
    or denied_seeds.stdout
):
    raise SystemExit("installed optional multi-seed training smoke failed")
print("Wheel bounded multi-seed training: OK")
equivalent = json.loads((root / "examples/synthetic_training.json").read_text())
equivalent["validation"].update(quantity="2.0", fee="1.00", initial_cash="1000.00", slippage="0.0")
equivalent["test"].update(quantity="2.000", fee="1.0", initial_cash="1e3", slippage="0.00")
equivalent_path = Path("equivalent-training.json")
equivalent_path.write_text(json.dumps(equivalent))
equivalent_run = subprocess.run(
    [str(cli), "train-q", str(equivalent_path)], capture_output=True, text=True, check=True
)
equivalent_report = json.loads(equivalent_run.stdout)

if (
    equivalent_report["evaluation"]["actions"] != report["evaluation"]["actions"]
    or equivalent_report["selection"]["selected_episode"] != report["selection"]["selected_episode"]
    or Decimal(equivalent_report["evaluation"]["economic_pnl_exact"])
    != Decimal(report["evaluation"]["economic_pnl_exact"])
):
    raise SystemExit("installed training changed outcomes for equivalent Decimal assumptions")
equivalent["test"]["quantity"] = "3"
equivalent_path.write_text(json.dumps(equivalent))
unequal = subprocess.run(
    [str(cli), "train-q", str(equivalent_path)], capture_output=True, text=True
)
if unequal.returncode != 2 or unequal.stdout:
    raise SystemExit("installed training accepted unequal Decimal assumptions")
for tape in ("train", "validation", "test"):
    for expected in ("session and coverage not checked", "lot_size", "tick_size"):
        if not any(
            warning.startswith(tape + ": ") and expected in warning
            for warning in report["warnings"]
        ):
            raise SystemExit("installed optional training omitted an unchecked profile constraint")


def quote(stamp, price):
    return {
        "at": stamp,
        "effective_at": stamp,
        "available_at": stamp,
        "ingested_at": stamp,
        "price": price,
    }


extreme = {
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
env = QuoteGymEnv(extreme)
env.reset()
_, _, term, trunc, info = env.step(0)
if term or trunc or info["action_mask"].tolist() != [1, 0, 0]:
    raise SystemExit("installed optional RL rejected hold at an unsupported action precision")
_, _, _, _, info = env.step(1)
if info["action_accepted"] or info["refusal"] != "arithmetic_exceeds_supported_precision":
    raise SystemExit("installed optional RL did not report action arithmetic refusal")
env.close()
print("Wheel optional Gymnasium and training smoke: OK")

# Generic adapter: every built-in environment through Gymnasium's own checker and gymnasium.make.
vq_gym.register_envs()
for env_id, env_config in (
    ("vietquant/Trading-v0", {}),
    ("vietquant/Trading-v0", {"actions": "continuous"}),
    ("vietquant/Portfolio-v0", {}),
    ("vietquant/Execution-v0", {}),
    ("vietquant/MarketMaking-v0", {}),
):
    raw = vq_gym.to_gymnasium(env_id, env_config)
    check_env(raw, skip_render_check=True)
    made = gymnasium.make(env_id, config=env_config)
    made.action_space.seed(0)
    _, made_info = made.reset(seed=0)
    steps = 0
    while steps < 50:
        steps += 1
        mask = made_info.get("action_mask")
        action = int(np.flatnonzero(mask)[0]) if mask is not None else made.action_space.sample()
        _, _, made_term, made_trunc, made_info = made.step(action)
        if made_term or made_trunc:
            break
    if steps < 2:
        raise SystemExit(f"installed {env_id} gymnasium.make rollout ended immediately")
    made.close()
vec = vq_gym.make_vec("vietquant/Execution-v0", 2)
vec.reset(seed=0)
vec.step(np.zeros(2, dtype=np.int64))
vec.close()
print("Wheel Gymnasium adapter for the four RL environments: OK")
