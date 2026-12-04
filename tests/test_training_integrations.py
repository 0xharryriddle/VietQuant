"""Framework adapters: TRL, verl, OpenRLHF, LLaMA-Factory, Axolotl and verifiers."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from vietquant.cli.main import main
from vietquant.evals.core import Target
from vietquant.training.build import build, parse_recipe
from vietquant.training.integrations import (
    axolotl,
    llamafactory,
    openrlhf,
    scan_dataset,
    verifiers_env,
    verl,
)
from vietquant.training.integrations import trl as vq_trl
from vietquant.training.records import TrainingDataError
from vietquant.training.rewards import RewardConfig, RewardError

TRUTH = json.dumps(Target("numeric", 42.0).to_dict())
BANK = {
    "name": "tiny",
    "seed": 5,
    "langs": ["en"],
    "splits": {"validation": 0.2, "test": 0.2},
    "sft": {"n": 20, "formats": ["chat", "sharegpt", "alpaca"]},
    "rlvr": {"n": 12},
    "preference": {"n": 10, "per_example": 1, "formats": ["dpo", "kto"]},
    "agentic": {"n": 4, "formats": ["openai", "sharegpt_tools"]},
}


@pytest.fixture(scope="module")
def bank(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("bank")
    build(parse_recipe(BANK), out / "ds")
    return out / "ds"


# ---------------------------------------------------------------------------------------- TRL


def test_trl_standard_completions_and_kwargs() -> None:
    logged_extra: dict[str, list] = {}
    metrics: dict[str, float] = {}
    out = vq_trl.vietquant_reward(
        completions=["Final answer: 42", "Final answer: 7", "no answer"],
        ground_truth=[TRUTH, TRUTH, TRUTH],
        prompts=["p", "p", "p"],
        completion_ids=[[1], [2], [3]],
        trainer_state=object(),
        log_extra=lambda name, values: logged_extra.update({name: values}),
        log_metric=lambda name, value: metrics.update({name: value}),
        task=["t", "t", "t"],
    )
    assert out == [1.0, 0.0, 0.0]
    assert logged_extra == {"correct": [1.0, 0.0, 0.0], "format": [1.0, 1.0, 0.0]}
    assert metrics["vietquant/correct_mean"] == pytest.approx(1 / 3)


def test_trl_conversational_completions() -> None:
    completions = [
        [{"role": "assistant", "content": "<think>6*7</think>Final answer: 42"}],
        [{"role": "assistant", "content": "Final answer: 41"}],
    ]
    assert vq_trl.vietquant_reward(completions, [TRUTH, TRUTH]) == [1.0, 0.0]


def test_trl_none_ground_truth_is_skipped_and_bad_one_raises() -> None:
    out = vq_trl.vietquant_reward(["Final answer: 42", "x"], [TRUTH, None])
    assert out == [1.0, None]
    with pytest.raises(RewardError):
        vq_trl.vietquant_reward(["x"], ["not json"])
    with pytest.raises(RewardError):
        vq_trl.vietquant_reward(["x"])
    with pytest.raises(RewardError):
        vq_trl.vietquant_reward(["x", "y"], [TRUTH])


def test_trl_reads_bank_answer_column() -> None:
    answer = {"type": "number", "value": 42.0, "rel": 0.01}
    assert vq_trl.vietquant_reward(["Final answer: 42"], answer=[answer]) == [1.0]


def test_trl_reward_function_names_and_shaping() -> None:
    func = vq_trl.make_reward_func(RewardConfig(format_weight=0.5), name="vq_shaped")
    assert func.__name__ == "vq_shaped"
    assert func(["Final answer: 42"], [TRUTH]) == [1.5]
    assert vq_trl.vietquant_format_reward(["Final answer: 1", "none"]) == [1.0, 0.0]
    penalty = vq_trl.make_length_penalty(target=1, limit=3)
    assert penalty(["a", "a b", "a b c d"]) == [-0.0, -0.5, -1.0]


def test_trl_row_shape() -> None:
    row = vq_trl.trl_row(
        [{"role": "user", "content": "q"}],
        Target("numeric", 1.0).to_dict(),
        id="b-1",
        benchmark="b",
        split="train",
        license="MIT",
    )
    assert set(row) == {"id", "prompt", "ground_truth", "benchmark", "split", "license", "lang"}
    assert json.loads(row["ground_truth"])["scorer"] == "numeric"


# --------------------------------------------------------------------------------------- verl


def test_verl_compute_score_signature_and_return_types() -> None:
    assert verl.compute_score("vietquant/x", "Final answer: 42", TRUTH) == 1.0
    assert verl.compute_score("vietquant/x", "Final answer: 1", TRUTH, {"a": 1}) == 0.0
    # newer verl passes extra keyword arguments
    assert (
        verl.compute_score(
            data_source="d",
            solution_str="Final answer: 42",
            ground_truth=TRUTH,
            extra_info=None,
            reward_router_address=None,
            reward_model_tokenizer=None,
        )
        == 1.0
    )
    detailed = verl.compute_score_detailed("d", "Final answer: 42", TRUTH)
    assert set(detailed) == {"score", "correct", "format", "length_penalty"}
    assert detailed["score"] == 1.0


def test_verl_row_has_the_five_fields_with_stable_extra_info() -> None:
    kwargs = {"benchmark": "b", "split": "train", "license": "MIT", "ability": "finance_qa"}
    rows = [
        verl.verl_row(
            [{"role": "user", "content": "q"}],
            Target("exact", "x").to_dict(),
            id=f"b-{i}",
            index=i,
            **kwargs,
        )
        for i in range(2)
    ]
    assert set(rows[0]) == {"data_source", "prompt", "ability", "reward_model", "extra_info"}
    assert rows[0]["data_source"] == "vietquant/b"
    assert rows[0]["reward_model"]["style"] == "rule"
    assert json.loads(rows[0]["reward_model"]["ground_truth"])["scorer"] == "exact"
    assert set(rows[0]["extra_info"]) == set(rows[1]["extra_info"])


def test_verl_reward_file_and_config_keys(tmp_path: Path) -> None:
    path = verl.write_reward_file(tmp_path / "x" / "vq_reward.py")
    assert path.is_absolute()
    ast.parse(path.read_text())
    assert "compute_score" in path.read_text()
    assert verl.CONFIG_KEYS_CURRENT[0].startswith("reward.custom_reward_function.path")
    assert verl.CONFIG_KEYS_LEGACY[0].startswith("custom_reward_function.path")


# ----------------------------------------------------------------------------------- OpenRLHF


def test_extract_response_from_common_templates() -> None:
    chatml = "<|im_start|>user\nQ?<|im_end|>\n<|im_start|>assistant\nFinal answer: 5<|im_end|>"
    assert openrlhf.extract_response(chatml, "Q?") == "Final answer: 5"
    assert openrlhf.extract_response(chatml) == "Final answer: 5"
    llama = (
        "<|start_header_id|>user<|end_header_id|>\n\nQ?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nFinal answer: 5<|eot_id|>"
    )
    assert openrlhf.extract_response(llama, "Q?") == "Final answer: 5"
    assert openrlhf.extract_response("Q? Final answer: 5</s>", "Q?") == "Final answer: 5"
    assert openrlhf.extract_response("xx[ANS] 5", marker="[ANS]") == "5"


def test_score_request_contract_and_errors() -> None:
    result = openrlhf.score_request(
        {"query": ["Q? Final answer: 42"], "prompts": ["Q?"], "labels": [TRUTH]}
    )
    assert result == {
        "rewards": [1.0],
        "scores": [1.0],
        "extra_logs": {"acc": [1.0], "format": [1.0]},
    }
    shaped = openrlhf.score_request(
        {"query": ["Final answer: 42"], "labels": [TRUTH]}, config=RewardConfig(format_weight=0.5)
    )
    assert shaped["rewards"] == [1.5] and shaped["scores"] == [1.0]
    with pytest.raises(RewardError):
        openrlhf.score_request({"query": ["x"]})
    with pytest.raises(RewardError, match=r"labels\[0\]"):
        openrlhf.score_request({"query": ["x"], "labels": ["nope"]})


def test_openrlhf_reward_func_file_is_valid_python(tmp_path: Path) -> None:
    path = openrlhf.write_reward_func_file(tmp_path / "f.py", marker="[A]")
    tree = ast.parse(path.read_text())
    assert any(isinstance(n, ast.FunctionDef) and n.name == "reward_func" for n in tree.body)
    assert "'[A]'" in path.read_text()


# ---------------------------------------------------------------------------- LLaMA-Factory


def test_dataset_info_json_shape(bank: Path) -> None:
    info = llamafactory.dataset_info(bank)
    assert info["vq_sft_chat_train"] == {
        "file_name": "sft/train.chat.jsonl",
        "formatting": "sharegpt",
        "columns": {"messages": "messages"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
            "system_tag": "system",
        },
    }
    assert info["vq_sft_sharegpt_train"]["columns"] == {
        "messages": "conversations",
        "system": "system",
    }
    assert info["vq_sft_alpaca_train"]["columns"] == {
        "prompt": "instruction",
        "query": "input",
        "response": "output",
        "system": "system",
    }
    dpo = info["vq_preference_dpo_train"]
    assert dpo["ranking"] is True
    assert dpo["file_name"] == "llamafactory/preference/train.dpo.jsonl"
    assert dpo["columns"] == {"messages": "messages", "chosen": "chosen", "rejected": "rejected"}
    kto = info["vq_preference_kto_train"]
    assert kto["columns"] == {"messages": "messages", "kto_tag": "kto_tag"}
    assert info["vq_agentic_sharegpt_tools_train"]["columns"]["tools"] == "tools"
    assert info["vq_agentic_openai_train"]["formatting"] == "openai"
    assert not any("rlvr" in name for name in info)
    for entry in info.values():
        assert (bank / entry["file_name"]).is_file()


def test_llamafactory_preference_rows_are_converted(bank: Path) -> None:
    llamafactory.write_dataset_info(bank)
    assert json.loads((bank / "dataset_info.json").read_text()).keys()
    dpo_row = json.loads(
        (bank / "llamafactory/preference/train.dpo.jsonl").read_text().splitlines()[0]
    )
    assert dpo_row["messages"][-1]["role"] == "user"
    assert dpo_row["chosen"]["role"] == dpo_row["rejected"]["role"] == "assistant"
    kto_row = json.loads(
        (bank / "llamafactory/preference/train.kto.jsonl").read_text().splitlines()[0]
    )
    assert kto_row["messages"][-1]["role"] == "assistant"
    assert isinstance(kto_row["kto_tag"], bool)
    # the original files and manifest still verify
    assert main(["training", "verify", str(bank)]) == 0


def test_scan_dataset_rejects_directory_without_data(tmp_path: Path) -> None:
    with pytest.raises(TrainingDataError):
        scan_dataset(tmp_path)


# ------------------------------------------------------------------------------------ Axolotl


def test_axolotl_snippets_and_converted_files(bank: Path, tmp_path: Path) -> None:
    written = axolotl.write_integration(bank, tmp_path)
    names = {p.name for p in written}
    assert {"axolotl_sft_chat.yml", "axolotl_preference_dpo.yml", "vq_rewards.py"} <= names
    chat = (tmp_path / "axolotl_sft_chat.yml").read_text()
    assert "type: chat_template" in chat and "field_messages: messages" in chat
    assert (tmp_path / "axolotl_sft_alpaca.yml").read_text().count("type: alpaca") == 1
    dpo = (tmp_path / "axolotl_preference_dpo.yml").read_text()
    assert dpo.startswith("rl: dpo") and "chat_template.default" in dpo
    assert str(tmp_path.resolve()) in dpo  # points at the converted copy
    row = json.loads((tmp_path / "axolotl/preference/train.dpo.jsonl").read_text().splitlines()[0])
    assert isinstance(row["chosen"], dict) and row["messages"]
    kto = json.loads((tmp_path / "axolotl/preference/train.kto.jsonl").read_text().splitlines()[0])
    assert isinstance(kto["prompt"], str) and isinstance(kto["completion"], str)
    grpo = (tmp_path / "axolotl_rlvr_rlvr.yml").read_text()
    assert "vq_rewards.vietquant_reward" in grpo and "vq_rewards.vq_transform" in grpo
    module = (tmp_path / "vq_rewards.py").read_text()
    ast.parse(module)
    assert "'answer'" in module  # the bank rlvr columns to remove


# ----------------------------------------------------------------------------------- verifiers


def test_verifiers_environment_package(bank: Path, tmp_path: Path) -> None:
    rlvr = next(f for f in scan_dataset(bank) if f.fmt == "rlvr" and f.split == "train")
    package = verifiers_env.write_environment(tmp_path, bank / rlvr.path, name="vq-tiny", limit=5)
    module = package / "vq_tiny"
    tasks = [json.loads(line) for line in (module / "tasks.jsonl").read_text().splitlines()]
    assert 0 < len(tasks) <= 5
    assert set(tasks[0]) == {"id", "system", "prompt", "ground_truth", "benchmark", "license"}
    assert json.loads(tasks[0]["ground_truth"])["type"]  # the bank Answer
    source = (module / "__init__.py").read_text()
    ast.parse(source)
    assert "from vietquant.training import rewards" in source
    assert "rewards.reward(trace.last_reply" in source
    assert '__all__ = ["VietQuantTaskset"]' in source
    pyproject = (package / "pyproject.toml").read_text()
    assert 'name = "vq-tiny"' in pyproject and "verifiers>=0.4.1" in pyproject


def test_verifiers_environment_rejects_bad_input(tmp_path: Path) -> None:
    row = {"id": "a", "prompt": [{"role": "user", "content": "q"}], "ground_truth": TRUTH}
    with pytest.raises(TrainingDataError):
        verifiers_env.write_environment(tmp_path, [row, row], name="vq-x")
    with pytest.raises(TrainingDataError):
        verifiers_env.write_environment(tmp_path, [row], name="Bad Name")
    with pytest.raises(TrainingDataError):
        verifiers_env.write_environment(tmp_path, [{**row, "ground_truth": ""}], name="vq-x")
    with pytest.raises(TrainingDataError):
        verifiers_env.write_environment(tmp_path, [], name="vq-x")


def test_verifiers_taskset_runs_when_verifiers_is_installed(tmp_path: Path) -> None:
    pytest.importorskip("verifiers.v1")
    import importlib
    import sys

    row = {
        "id": "a",
        "prompt": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 6 times 7?"},
        ],
        "reward_model": {"ground_truth": TRUTH},
        "extra_info": {"benchmark": "b", "license": "MIT"},
    }
    verifiers_env.write_environment(tmp_path, [row], name="vq-live")
    sys.path.insert(0, str(tmp_path / "vq-live"))
    try:
        module = importlib.import_module("vq_live")
        from verifiers.v1.configs.taskset import TasksetConfig

        taskset = module.VietQuantTaskset(TasksetConfig())
        (task,) = list(taskset)
        assert task.data.system_prompt == "Be brief."

        class Trace:
            last_reply = "Final answer: 42"

        import asyncio

        assert asyncio.run(task.correct(Trace())) == 1.0
    finally:
        sys.path.remove(str(tmp_path / "vq-live"))
        sys.modules.pop("vq_live", None)


# ---------------------------------------------------------------------------------------- CLI


def test_integrate_cli_writes_files(bank: Path, tmp_path: Path) -> None:
    assert main(["training", "integrate", "openrlhf", str(bank), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "vq_reward_func.py").is_file()
    assert main(["training", "integrate", "verl", str(bank), "--out", str(tmp_path / "v")]) == 0
    assert (tmp_path / "v" / "vq_reward.py").is_file()
    assert main(["training", "integrate", "trl", str(bank), "--out", str(tmp_path / "t")]) == 2
    assert (
        main(["training", "integrate", "verifiers", str(bank), "--out", str(tmp_path / "e")]) == 0
    )
    assert any((tmp_path / "e").glob("vq-*/pyproject.toml"))
