"""``vietquant app`` (local web app) and ``vietquant plugins`` (extension inventory)."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path


def add_kit_parsers(commands: argparse._SubParsersAction) -> None:
    """Register ``app`` and ``plugins`` on the top-level parser."""
    app = commands.add_parser("app", help="open the local VietQuant app on 127.0.0.1")
    app.add_argument("--port", type=int, default=8700, help="loopback port (0 picks a free one)")
    app.add_argument(
        "--workspace",
        type=Path,
        default=Path("."),
        help="directory whose CSV files the app may list, read and add (default: cwd)",
    )
    app.add_argument("--open", action="store_true", help="open the app in a browser")

    plugins = commands.add_parser("plugins", help="list strategies, models and data plugins")
    plugins.add_argument("--json", action="store_true", help="print JSON instead of a table")


def run_kit(args: argparse.Namespace) -> int:
    if args.command == "plugins":
        return _plugins(args)
    return _app(args)


def _plugins(args: argparse.Namespace) -> int:
    from vietquant.plugins import PluginError, describe_plugins

    try:
        rows = describe_plugins()
    except PluginError as exc:
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rows, ensure_ascii=True, sort_keys=True))
    else:
        width = max(len(row["kind"]) for row in rows)
        for row in rows:
            status = "" if row["status"] == "ok" else f"  [{row['error']}]"
            print(f"{row['kind']:<{width}}  {row['name']:<24} {row['source']:<16} {status}")
    return 1 if any(row["status"] != "ok" for row in rows) else 0


def _app(args: argparse.Namespace) -> int:
    from vietquant.app.server import AppServer

    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print("vietquant: error: --workspace must be an existing directory", file=sys.stderr)
        return 2
    try:
        server = AppServer(port=args.port, workspace=workspace)
    except OSError as exc:
        reason = exc.strerror or exc
        print(
            f"vietquant: error: cannot listen on 127.0.0.1:{args.port}: {reason}", file=sys.stderr
        )
        return 2
    print(f"VietQuant app: {server.url}  (workspace {workspace}; Ctrl+C to stop)", file=sys.stderr)
    if args.open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0
