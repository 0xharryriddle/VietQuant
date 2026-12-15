"""The comparison logic of ``tools/check_types.py``, on hand-made pyright reports (no pyright)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "vietquant_check_types", REPO / "tools" / "check_types.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load the type checker script")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # @dataclass resolves its annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def diag(
    path: str, line: int, message: str, rule: str = "reportArgumentType", severity: str = "error"
) -> dict:
    return {
        "file": str(REPO / path),
        "severity": severity,
        "rule": rule,
        "message": message,
        "range": {
            "start": {"line": line - 1, "character": 0},
            "end": {"line": line - 1, "character": 1},
        },
    }


def run(tool: ModuleType, baseline_report: list[dict], report: list[dict]):
    base, _ = tool.collect({"generalDiagnostics": baseline_report}, REPO)
    now, lines = tool.collect({"generalDiagnostics": report}, REPO)
    return tool.compare(now, base), lines


A = diag("src/vietquant/a.py", 10, 'Argument of type "str" cannot be assigned')
B = diag(
    "src/vietquant/b.py", 7, '"x" is not a known attribute of "None"', "reportOptionalMemberAccess"
)


def test_a_new_error_fails(tool: ModuleType) -> None:
    result, lines = run(tool, [A], [A, B])
    assert not result.ok
    key = tool.Key("src/vietquant/b.py", "reportOptionalMemberAccess", B["message"])
    assert result.new == {key: 1}
    assert lines[key] == [7]


def test_a_growing_count_is_a_new_error(tool: ModuleType) -> None:
    again = diag("src/vietquant/a.py", 90, A["message"])
    result, _ = run(tool, [A], [A, again])
    assert not result.ok
    assert sum(result.new.values()) == 1


def test_moving_code_within_a_file_passes(tool: ModuleType) -> None:
    moved = diag("src/vietquant/a.py", 250, A["message"])
    result, _ = run(tool, [A, B], [moved, B])
    assert result.ok and not result.new and not result.fixed


def test_a_fixed_error_is_reported_and_passes(tool: ModuleType) -> None:
    result, _ = run(tool, [A, B], [B])
    assert result.ok
    assert result.fixed == {tool.Key("src/vietquant/a.py", "reportArgumentType", A["message"]): 1}


def test_a_different_message_or_file_is_new(tool: ModuleType) -> None:
    other_message = diag("src/vietquant/a.py", 10, 'Argument of type "int" cannot be assigned')
    other_file = diag("src/vietquant/c.py", 10, A["message"])
    assert not run(tool, [A], [other_message])[0].ok
    assert not run(tool, [A], [other_file])[0].ok


def test_only_the_first_message_line_is_the_key(tool: ModuleType) -> None:
    detailed = diag("src/vietquant/a.py", 10, A["message"] + "\n  detail that changes\n    more")
    assert run(tool, [A], [detailed])[0].ok


def test_warnings_and_unresolved_third_party_imports_are_ignored(tool: ModuleType) -> None:
    warning = diag("src/vietquant/a.py", 1, "x", "reportUnsupportedDunderAll", "warning")
    optional = diag(
        "src/vietquant/a.py", 2, 'Import "numpy" could not be resolved', "reportMissingImports"
    )
    own = diag(
        "src/vietquant/a.py",
        3,
        'Import "vietquant.nope" could not be resolved',
        "reportMissingImports",
    )
    result, _ = run(tool, [], [warning, optional])
    assert result.ok
    result, _ = run(tool, [], [own])
    assert not result.ok


def test_the_baseline_file_round_trips(tool: ModuleType, tmp_path: Path) -> None:
    counts, _ = tool.collect({"generalDiagnostics": [A, A, B]}, REPO)
    path = tmp_path / "baseline.json"
    path.write_text(tool.dump_baseline(counts), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["pyright"] == tool.PYRIGHT_VERSION
    assert tool.load_baseline(path) == counts
    assert json.loads(tool.dump_baseline({}))["errors"] == []


def test_main_exit_codes_from_a_saved_report(tool: ModuleType, tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    baseline = tmp_path / "baseline.json"
    report.write_text(json.dumps({"generalDiagnostics": [A]}), encoding="utf-8")
    args = ["--from-json", str(report), "--baseline", str(baseline)]
    assert tool.main(args) == 2  # no baseline yet
    assert tool.main([*args, "--update"]) == 0
    assert tool.main(args) == 0
    report.write_text(json.dumps({"generalDiagnostics": [A, B]}), encoding="utf-8")
    assert tool.main(args) == 1
