"""Isolate two methods from a separately fetched, pinned MLflow source file.

No MLflow package, VietQuant integration, network, file-store IO or backend is run.
The source file is not bundled; provide the exact pinned file explicitly.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

SOURCE_SHA256 = "56d66fc727213512b30632ce6b166549446cebed2c296ff5a0564a9d43b31411"
METHODS = {"_log_run_metric", "_get_metric_from_line"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="exact pinned mlflow file_store.py")
    args = parser.parse_args()
    source = args.source.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise SystemExit("Source digest mismatch; refusing unpinned code")
    tree = ast.parse(source, filename=str(args.source))
    stores = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FileStore"
    ]
    if len(stores) != 1:
        raise SystemExit("Expected exactly one FileStore class")
    methods = [
        node
        for node in stores[0].body
        if isinstance(node, ast.FunctionDef) and node.name in METHODS
    ]
    if len(methods) != len(METHODS) or {node.name for node in methods} != METHODS:
        raise SystemExit("Expected both exact method names once")
    for node in methods:
        node.decorator_list = []
    writes: list[tuple[str, str]] = []
    env = {
        "make_containing_dirs": lambda path: None,
        "append_to": lambda path, line: writes.append((path, line)),
        "Metric": lambda **kwargs: SimpleNamespace(**kwargs),
    }
    module = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))
    exec(compile(module, str(args.source), "exec"), env)  # noqa: S102 - pinned research source
    store = SimpleNamespace(_get_metric_path=lambda *unused: "virtual")
    info = SimpleNamespace(experiment_id="synthetic", run_id="synthetic")
    for label, dataset, digest, expected in (
        ("no_dataset", None, None, 7),
        ("dataset", "fixture", "abc", 0),
    ):
        metric = SimpleNamespace(
            key="score",
            timestamp=100,
            value=1.0,
            step=7,
            dataset_name=dataset,
            dataset_digest=digest,
        )
        env["_log_run_metric"](store, info, metric)
        _, line = writes[-1]
        parsed = env["_get_metric_from_line"]("synthetic", "score", line, "synthetic")
        print(
            label,
            "fields",
            len(line.split()),
            "written_step",
            metric.step,
            "parsed_step",
            parsed.step,
        )
        if parsed.step != expected:
            raise SystemExit(f"Unexpected synthetic result: {label}")
    print("Scope: pinned methods with fakes; no package, backend IO, network or product test")


if __name__ == "__main__":
    main()
