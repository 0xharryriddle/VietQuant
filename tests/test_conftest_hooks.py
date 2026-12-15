"""The session hooks in ``tests/conftest.py``: slow tier and the opt-in order shuffle."""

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
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    slow: slow tier\n")
    for name, count in FILES.items():
        body = "".join(f"def test_{i:02d}():\n    pass\n\n\n" for i in range(count))
        (tmp_path / name).write_text(body)
    return tmp_path


def _collect(suite: Path, *args: str, shuffle: str | None = None) -> list[str]:
    env = {
        k: v for k, v in os.environ.items() if k not in {"PYTEST_ADDOPTS", "VIETQUANT_TEST_SHUFFLE"}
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
