"""The session hooks in ``tests/conftest.py``: slow tier, opt-in order shuffle and sharding."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FILES = {
    "test_one.py": 12,
    "test_two.py": 12,
    "test_verify_execution_guard.py": 2,
}


@pytest.fixture
def mini_suite(tmp_path: Path) -> Path:
    shutil.copy2(HERE / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    slow: slow tier\n    native: needs the Rust core\n"
    )
    for name, count in FILES.items():
        body = "".join(f"def test_{i:02d}():\n    pass\n\n\n" for i in range(count))
        (tmp_path / name).write_text(body)
    return tmp_path


def _collect(suite: Path, *args: str, shuffle: str | None = None) -> list[str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTEST_ADDOPTS", "VIETQUANT_TEST_SHUFFLE", "VIETQUANT_TEST_SHARD"}
    }
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    if shuffle is not None:
        env["VIETQUANT_TEST_SHUFFLE"] = shuffle
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
        cwd=suite,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    return [line for line in out.splitlines() if "::" in line]


def test_default_order_is_definition_order_with_slow_first(mini_suite: Path) -> None:
    ids = _collect(mini_suite)
    assert ids[:2] == [f"test_verify_execution_guard.py::test_{i:02d}" for i in range(2)]
    rest = ids[2:]
    assert rest == [f"{f}::test_{i:02d}" for f in ("test_one.py", "test_two.py") for i in range(12)]


def test_shuffle_is_seeded_and_stays_within_each_file(mini_suite: Path) -> None:
    plain = _collect(mini_suite)
    first = _collect(mini_suite, shuffle="7")
    assert first == _collect(mini_suite, shuffle="7")
    assert first != _collect(mini_suite, shuffle="8")
    assert first != plain
    assert sorted(first) == sorted(plain)
    # the files keep their order and stay contiguous
    assert [i.split("::")[0] for i in first] == [i.split("::")[0] for i in plain]


def test_slow_tier_is_deselected_by_marker(mini_suite: Path) -> None:
    fast = _collect(mini_suite, "-m", "not slow")
    assert fast and not any(i.startswith("test_verify_execution_guard.py") for i in fast)
    slow = _collect(mini_suite, "-m", "slow")
    assert slow and all(i.startswith("test_verify_execution_guard.py") for i in slow)


# --- VIETQUANT_TEST_SHARD --------------------------------------------------------------------


@pytest.fixture
def shard_suite(mini_suite: Path) -> Path:
    # unequal files, so the greedy split has something to balance
    for name, count in {"test_three.py": 30, "test_four.py": 5, "test_five.py": 1}.items():
        body = "".join(f"def test_{i:02d}():\n    pass\n\n\n" for i in range(count))
        (mini_suite / name).write_text(body)
    return mini_suite


def _run(suite: Path, shard: str | None, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        k: v for k, v in os.environ.items() if k not in {"PYTEST_ADDOPTS", "VIETQUANT_TEST_SHARD"}
    }
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    if shard is not None:
        env["VIETQUANT_TEST_SHARD"] = shard
    return subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *args],
        cwd=suite,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _ids(result: subprocess.CompletedProcess[str]) -> list[str]:
    # exit code 5: nothing selected (a shard of only slow files under ``-m "not slow"``)
    assert result.returncode in (0, 5), result.stdout + result.stderr
    return [line for line in result.stdout.splitlines() if "::" in line]


@pytest.mark.parametrize("count", [2, 3])
def test_shards_partition_the_selection_and_keep_files_whole(shard_suite: Path, count: int) -> None:
    everything = _ids(_run(shard_suite, None))
    shards = [_ids(_run(shard_suite, f"{i}/{count}")) for i in range(1, count + 1)]
    assert sorted(i for shard in shards for i in shard) == sorted(everything)
    assert sum(map(len, shards)) == len(everything)  # disjoint: no test twice
    files = [{i.split("::")[0] for i in shard} for shard in shards]
    for a in range(count):
        for b in range(a + 1, count):
            assert not files[a] & files[b]  # a file lives in one shard only
    assert all(shards)  # none is empty


def test_the_heaviest_files_go_to_different_shards(shard_suite: Path) -> None:
    # the slow file counts for more than its size, and test_three.py is the biggest of the rest
    files = [{i.split("::")[0] for i in _ids(_run(shard_suite, f"{k}/2"))} for k in (1, 2)]
    slow = next(f for f in files if "test_verify_execution_guard.py" in f)
    other = next(f for f in files if f is not slow)
    assert "test_three.py" in other
    assert len(other) == len(FILES) + 3 - 1  # everything else


def test_a_shard_applies_after_the_marker_selection(shard_suite: Path) -> None:
    fast = _ids(_run(shard_suite, None, "-m", "not slow"))
    union = [i for k in (1, 2) for i in _ids(_run(shard_suite, f"{k}/2", "-m", "not slow"))]
    assert sorted(union) == sorted(fast)


def test_the_shard_is_shown_in_the_report_header(shard_suite: Path) -> None:
    result = _run(shard_suite, "2/3", "-v")  # -v undoes -q, which hides the header
    assert "test shard: 2 of 3" in result.stdout


@pytest.mark.parametrize("value", ["0/2", "3/2", "1/0", "1of2", "1/", "/2", "a/b", "-1/2", "1/2/3"])
def test_a_bad_shard_value_is_a_usage_error(shard_suite: Path, value: str) -> None:
    result = _run(shard_suite, value)
    assert result.returncode == 4
    assert "VIETQUANT_TEST_SHARD" in result.stdout + result.stderr


def test_an_empty_shard_value_means_no_sharding(shard_suite: Path) -> None:
    assert _ids(_run(shard_suite, "")) == _ids(_run(shard_suite, None))
