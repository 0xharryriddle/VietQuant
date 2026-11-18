"""Run pytest and refuse a successful gate without a complete passing test."""

from __future__ import annotations

import sys

import pytest


class ExecutionGuard:
    """Count tests whose setup, call and teardown passed without xfail/xpass."""

    def __init__(self) -> None:
        self._reports: dict[str, dict[str, pytest.TestReport]] = {}
        self.passed = 0

    def pytest_configure(self, config: pytest.Config) -> None:
        if config.getoption("runxfail"):
            pytest.exit("--runxfail is not allowed in verification", returncode=1)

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


def main() -> int:
    guard = ExecutionGuard()
    result = int(pytest.main(sys.argv[1:], plugins=[guard]))
    if result == 0 and guard.passed == 0:
        print("Verification requires at least one passing test", file=sys.stderr)
        return int(pytest.ExitCode.TESTS_FAILED)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
