"""Run pytest and refuse a successful gate without a complete passing test.

Test modules skipped as a whole at collection (a module-level ``pytest.importorskip`` or
``pytest.skip(allow_module_level=True)``) are listed after the run.  A module skipped because an
optional package in :data:`ALLOWED_MODULE_SKIPS` is missing is reported and allowed; any other
module skip fails the gate, so a test module cannot drop out of verification unnoticed.
"""

from __future__ import annotations

import re
import sys

import pytest

#: Optional third-party packages (extras) a verification environment may lack; a test module
#: that skips at import because one of them is missing is reported, not failed.
ALLOWED_MODULE_SKIPS = frozenset(
    {
        "duckdb",
        "gymnasium",
        "hftbacktest",
        "lightgbm",
        "matplotlib",
        "numba",
        "numpy",
        "pyarrow",
        "sklearn",
        "talib",
        "torch",
    }
)
_MISSING = re.compile(r"could not import '([\w.]+)'")


class ExecutionGuard:
    """Count tests whose setup, call and teardown passed without xfail/xpass, and record the
    test modules skipped at collection."""

    def __init__(self) -> None:
        self._reports: dict[str, dict[str, pytest.TestReport]] = {}
        self.passed = 0
        self.module_skips: dict[str, str] = {}

    def pytest_configure(self, config: pytest.Config) -> None:
        if config.getoption("runxfail"):
            pytest.exit("--runxfail is not allowed in verification", returncode=1)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            longrepr = report.longrepr
            reason = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)
            self.module_skips[report.nodeid] = reason

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        # Subtest reports may also have when="call", including during fixture teardown.
        # Count only pytest's ordinary report type; custom subclasses fail closed.
        if type(report) is not pytest.TestReport:
            return
        phases = self._reports.setdefault(report.nodeid, {})
        phases[report.when] = report
        if report.when == "teardown":
            if all(
                phase in phases and phases[phase].passed and not hasattr(phases[phase], "wasxfail")
                for phase in ("setup", "call", "teardown")
            ):
                self.passed += 1
            del self._reports[report.nodeid]

    def refused_skips(self) -> list[str]:
        """The skipped modules whose reason is not a missing package of the allowlist."""
        refused = []
        for nodeid, reason in sorted(self.module_skips.items()):
            missing = _MISSING.search(reason)
            if missing is None or missing.group(1).partition(".")[0] not in ALLOWED_MODULE_SKIPS:
                refused.append(nodeid)
        return refused


def main() -> int:
    guard = ExecutionGuard()
    result = int(pytest.main(sys.argv[1:], plugins=[guard]))
    for nodeid, reason in sorted(guard.module_skips.items()):
        print(f"module skipped: {nodeid}: {reason}", file=sys.stderr)
    refused = guard.refused_skips()
    if refused:
        print(
            "Verification refuses module skips outside the allowlist of optional packages: "
            + ", ".join(refused),
            file=sys.stderr,
        )
        return result or int(pytest.ExitCode.TESTS_FAILED)
    if result == 0 and guard.passed == 0:
        print("Verification requires at least one passing test", file=sys.stderr)
        return int(pytest.ExitCode.TESTS_FAILED)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
