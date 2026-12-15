"""Fail on new pyright errors; tolerate the ones recorded in the committed baseline.

``pyproject.toml`` (``[tool.pyright]``) sets what is checked.  This script runs pyright (pinned
below) with ``--outputjson``, keeps the errors and compares them with
``tools/types_baseline.json``.

The baseline is keyed on ``(file, rule, message)`` with a count, not on line numbers, so moving
code inside a file does not change it.  A key that is absent from the baseline, or whose count
grew, is a new error and fails the run.  Keys that vanished or shrank are reported as fixed (the
run still passes); ``--update`` rewrites the baseline to the current state.

Two kinds of diagnostics never reach the baseline:

* warnings (only errors are tracked), and
* ``Import "x" could not be resolved`` for a module outside ``vietquant``.  Every third-party
  library is optional and imported lazily, so whether one resolves depends on the machine.

Pyright runs against an empty virtual environment (``--python`` picks another interpreter), so
the diagnostics do not depend on which extras happen to be installed.  Only the first line of a
message is kept: the indented lines below it explain the first and shift with unrelated edits.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import venv
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

# The one place the pyright version is pinned.  CI caches the downloaded pyright on this file.
PYRIGHT_VERSION = "1.1.414"
ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools" / "types_baseline.json"
FORMAT = 1

_UNRESOLVED = re.compile(r'^Import "([^"]+)" could not be resolved')


class Key(NamedTuple):
    file: str
    rule: str
    message: str


@dataclass(frozen=True)
class Comparison:
    new: dict[Key, int]  # key -> how many more than the baseline allows
    fixed: dict[Key, int]  # key -> how many fewer than the baseline records

    @property
    def ok(self) -> bool:
        return not self.new


def _relative(path: str, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _optional_import(message: str) -> bool:
    match = _UNRESOLVED.match(message)
    return bool(match) and match[1].split(".")[0] != "vietquant"


def collect(
    report: Mapping[str, Any], root: Path = ROOT
) -> tuple[Counter[Key], dict[Key, list[int]]]:
    """The errors of a pyright ``--outputjson`` report: counts per key, and the 1-based lines."""
    counts: Counter[Key] = Counter()
    lines: dict[Key, list[int]] = defaultdict(list)
    for diag in report.get("generalDiagnostics", ()):
        if diag.get("severity") != "error":
            continue
        message = str(diag.get("message", "")).split("\n", 1)[0].replace(str(root), "").strip()
        if _optional_import(message):
            continue
        key = Key(_relative(str(diag.get("file", "")), root), str(diag.get("rule", "")), message)
        counts[key] += 1
        lines[key].append(int(diag.get("range", {}).get("start", {}).get("line", 0)) + 1)
    return counts, lines


def compare(current: Mapping[Key, int], baseline: Mapping[Key, int]) -> Comparison:
    new = {k: n - baseline.get(k, 0) for k, n in current.items() if n > baseline.get(k, 0)}
    fixed = {k: n - current.get(k, 0) for k, n in baseline.items() if n > current.get(k, 0)}
    return Comparison(new, fixed)


def load_baseline(path: Path) -> Counter[Key]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: unsupported baseline format {data.get('format')!r}")
    return Counter(
        {Key(e["file"], e["rule"], e["message"]): int(e["count"]) for e in data["errors"]}
    )


def dump_baseline(counts: Mapping[Key, int], version: str = PYRIGHT_VERSION) -> str:
    """One entry per line, sorted, so a diff shows exactly the entries that changed."""
    entries = [
        json.dumps(
            {"file": k.file, "rule": k.rule, "message": k.message, "count": n}, ensure_ascii=False
        )
        for k, n in sorted(counts.items())
    ]
    body = ",\n    ".join(entries)
    return (
        "{\n"
        f'  "format": {FORMAT},\n'
        f'  "pyright": "{version}",\n'
        '  "errors": [' + (f"\n    {body}\n  " if entries else "") + "]\n"
        "}\n"
    )


def _runner() -> list[str]:
    if shutil.which("uvx"):
        return ["uvx", f"pyright@{PYRIGHT_VERSION}"]
    if shutil.which("npx"):
        return ["npx", "--yes", f"pyright@{PYRIGHT_VERSION}"]
    raise SystemExit("check_types: neither uvx nor npx is on PATH; install uv or Node.js")


def run_pyright(python: str | None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="vq-types-") as tmp:
        if python is None:
            venv.EnvBuilder(with_pip=False).create(tmp)
            python = str(Path(tmp, "Scripts" if sys.platform == "win32" else "bin", "python"))
        cmd = [*_runner(), "--pythonpath", python, "--outputjson"]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    # pyright exits 1 when it found errors; anything else non-zero is a failure to run
    try:
        report = json.loads(proc.stdout)
        if proc.returncode not in (0, 1) or report["summary"]["filesAnalyzed"] == 0:
            raise ValueError(f"pyright exited {proc.returncode}")
    except (ValueError, KeyError) as exc:
        sys.stderr.write(proc.stderr[-2000:] + proc.stdout[-2000:] + f"\ncheck_types: {exc}\n")
        raise SystemExit(2) from exc
    return report


def _by_file(keys: Iterable[Key]) -> dict[str, list[Key]]:
    grouped: dict[str, list[Key]] = defaultdict(list)
    for key in sorted(keys):
        grouped[key.file].append(key)
    return grouped


def _rules(counts: Mapping[Key, int]) -> str:
    by_rule: Counter[str] = Counter()
    for key, n in counts.items():
        by_rule[key.rule] += n
    return ", ".join(f"{rule or '(no rule)'} {n}" for rule, n in by_rule.most_common())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--update", action="store_true", help="rewrite the baseline to the current errors"
    )
    parser.add_argument(
        "--baseline", type=Path, default=BASELINE, help="baseline file (default: %(default)s)"
    )
    parser.add_argument(
        "--python", help="interpreter pyright resolves imports against (default: an empty venv)"
    )
    parser.add_argument(
        "--from-json",
        type=Path,
        help="read a saved `pyright --outputjson` report instead of running pyright",
    )
    args = parser.parse_args(argv)

    started = time.monotonic()
    if args.from_json:
        report = json.loads(args.from_json.read_text(encoding="utf-8"))
    else:
        report = run_pyright(args.python)
    current, lines = collect(report)
    total = sum(current.values())

    if args.update:
        args.baseline.write_text(dump_baseline(current), encoding="utf-8")
        print(f"check_types: baseline written, {total} errors ({_rules(current)})")
        return 0

    try:
        baseline = load_baseline(args.baseline)
    except (OSError, ValueError, KeyError) as exc:
        print(
            f"check_types: cannot read the baseline ({exc}); create it with --update",
            file=sys.stderr,
        )
        return 2
    result = compare(current, baseline)

    if result.fixed:
        gone = sum(result.fixed.values())
        print(f"check_types: {gone} baseline errors no longer occur (run --update to drop them):")
        for file, keys in _by_file(result.fixed).items():
            for key in keys:
                print(f"  fixed  {file}: {key.rule}: {key.message} (x{result.fixed[key]})")
    if result.new:
        print(f"check_types: {sum(result.new.values())} new errors not in the baseline:")
        for file, keys in _by_file(result.new).items():
            for key in keys:
                where = ",".join(str(n) for n in sorted(lines[key]))
                print(f"  {file}:{where}: {key.rule}: {key.message} (x{result.new[key]} new)")
        print(
            "Fix them; if one is deliberate, run `python tools/check_types.py --update` and commit."
        )
        return 1
    print(
        f"check_types: ok, {total} errors, all in the baseline ({sum(baseline.values())} recorded) "
        f"[{time.monotonic() - started:.0f}s, pyright {PYRIGHT_VERSION}]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
