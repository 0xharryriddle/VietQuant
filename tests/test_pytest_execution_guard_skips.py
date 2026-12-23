"""The execution guard lists test modules skipped at collection and refuses unexpected ones."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / "tools" / "pytest_execution_guard.py"
PASSING = "def test_ok():\n    assert 1 == 1\n"


def _run(tmp_path: Path, skipped: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "test_ok.py").write_text(PASSING, encoding="utf-8")
    (tmp_path / "test_gone.py").write_text(f"import pytest\n\n{skipped}\n\n{PASSING}")
    return subprocess.run(
        [sys.executable, str(GUARD), "-q", "-p", "no:cacheprovider", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )


def test_a_module_skipped_for_a_missing_optional_package_is_listed_and_allowed(tmp_path):
    done = _run(tmp_path, 'pytest.importorskip("talib_not_installed_here")')
    assert done.returncode == 1  # the stand-in package is not on the allowlist
    done = _run(tmp_path, "import sys\nsys.modules['hftbacktest'] = None\n"
                'pytest.importorskip("hftbacktest")')  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "module skipped: test_gone.py: Skipped: could not import 'hftbacktest'" in done.stderr


def test_any_other_module_skip_fails_the_gate(tmp_path):
    done = _run(tmp_path, 'pytest.skip("no reason given", allow_module_level=True)')
    assert done.returncode == 1
    assert "module skipped: test_gone.py: Skipped: no reason given" in done.stderr
    assert "refuses module skips outside the allowlist" in done.stderr
    assert "test_gone.py" in done.stderr.splitlines()[-1]
