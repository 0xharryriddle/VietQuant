"""``vietquant serve``: run the multi-user REST + WebSocket API server."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

TOKENS_ENV = "VIETQUANT_SERVER_TOKENS"


def add_serve_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``serve`` on the top-level parser."""
    serve = commands.add_parser(
        "serve",
        help="run the API server (REST + WebSocket, bearer tokens)",
        description=(
            "Serve the VietQuant API.  Binds 127.0.0.1 unless --host says otherwise; any other "
            f"host needs tokens in ${TOKENS_ENV} (or --tokens): comma-separated "
            "name:sha256(token) or name:role:sha256(token) entries (role read|trader|risk, default "
            "read), or the path of a file with one entry per line."
        ),
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8800)
    serve.add_argument("--tokens", help=f"token spec or file (default: ${TOKENS_ENV})")
    serve.add_argument("--workspace", type=Path, help="directory of CSV bars configs may use")
    serve.add_argument("--experiments-dir", type=Path, help="experiment store root")
    serve.add_argument(
        "--macro-store",
        type=Path,
        help="SQLite macro store served read-only on /macro (default: $VIETQUANT_MACRO if set)",
    )
    serve.add_argument("--max-body-bytes", type=int, default=1 << 20)
    serve.add_argument("--rate-limit", type=float, default=120.0, help="requests/minute per token")
    serve.add_argument("--max-jobs", type=int, default=2, help="concurrently running jobs")
    serve.add_argument("--max-queue", type=int, default=8, help="jobs allowed to wait")
    serve.add_argument(
        "--max-trials", type=int, default=200, help="trials or candidates per research job"
    )
    serve.add_argument(
        "--max-workers", type=int, default=2, help="parallel evaluations per search job"
    )
    serve.add_argument(
        "--research-timeout",
        type=float,
        default=120.0,
        metavar="S",
        help="soft wall-clock budget of one search, seconds",
    )
    serve.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help="allow this browser origin (repeatable; '*' needs tokens); CORS is off by default",
    )
    serve.add_argument(
        "--node",
        action="append",
        default=[],
        type=Path,
        metavar="CONFIG",
        help="expose this trading-node config under /nodes (repeatable; loaded at startup only)",
    )
    serve.add_argument(
        "--allow-live",
        action="store_true",
        help="let --node configs with mode 'live' load (they also need their own acknowledgement)",
    )
    serve.add_argument(
        "--node-market-data-ms",
        type=int,
        metavar="MS",
        help="also stream trades/quotes/bars on node topics, at most one per instrument per MS",
    )
    serve.add_argument(
        "--hash-token", action="store_true", help="read a token on stdin, print its sha256"
    )
    serve.add_argument(
        "--new-token", action="store_true", help="print a fresh token and its sha256"
    )


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def _macro_store(args: argparse.Namespace) -> str | None:
    chosen = args.macro_store or os.environ.get("VIETQUANT_MACRO")
    return str(chosen) if chosen else None


def run_serve(args: argparse.Namespace) -> int:
    """Start the server; configuration problems exit 2 with a short message."""
    from vietquant.server import (
        ApiServer,
        AuthError,
        ServerConfig,
        ServerConfigError,
        TokenStore,
        hash_token,
        serve,
    )
    from vietquant.server.auth import new_token

    if args.hash_token:
        print(hash_token(sys.stdin.readline().strip()))
        return 0
    if args.new_token:
        token = new_token()
        print(f"token:  {token}\nsha256: {hash_token(token)}")
        return 0
    try:
        spec = args.tokens if args.tokens is not None else os.environ.get(TOKENS_ENV, "")
        config = ServerConfig(
            host=args.host,
            port=args.port,
            tokens=TokenStore.parse(spec),
            workspace=str(args.workspace) if args.workspace else None,
            macro_store=_macro_store(args),
            experiments_dir=str(args.experiments_dir) if args.experiments_dir else None,
            max_body_bytes=args.max_body_bytes,
            rate_per_minute=args.rate_limit,
            max_jobs=args.max_jobs,
            max_queue=args.max_queue,
            max_trials=args.max_trials,
            max_workers=args.max_workers,
            research_timeout_s=args.research_timeout,
            cors_origins=tuple(args.cors_origin),
        )
        config.validate()
    except (AuthError, ServerConfigError, OSError) as exc:
        return _fail(str(exc))
    for warning in config.warnings():
        print(f"vietquant: warning: {warning}", file=sys.stderr)
    extensions = []
    if args.node:
        try:
            from vietquant.server.nodes import load_node_specs, node_extension

            specs = load_node_specs(args.node)
            live = sorted(s.name for s in specs if s.config.get("mode") == "live")
            if args.allow_live and live and not len(config.tokens):
                return _fail(
                    f"--allow-live with live node(s) {', '.join(live)} needs bearer tokens "
                    "(VIETQUANT_SERVER_TOKENS or --tokens): without them every local client "
                    "and any web page could start a real-money node"
                )
            extensions.append(
                node_extension(
                    specs,
                    allow_live=args.allow_live,
                    market_data_ms=args.node_market_data_ms,
                )
            )
        except ValueError as exc:  # includes NodeConfigError
            return _fail(str(exc))
    elif args.allow_live or args.node_market_data_ms is not None:
        return _fail("--allow-live and --node-market-data-ms need at least one --node CONFIG")

    def ready(server: ApiServer) -> None:
        print(
            f"vietquant: serving on http://{config.host}:{server.port}", file=sys.stderr, flush=True
        )

    try:
        asyncio.run(serve(config, extensions=extensions, on_ready=ready))
    except OSError as exc:
        return _fail(f"cannot listen on {config.host}:{config.port}: {exc.strerror or exc}")
    except KeyboardInterrupt:
        pass
    return 0
