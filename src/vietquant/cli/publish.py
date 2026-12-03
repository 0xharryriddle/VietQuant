"""``vietquant publish hf-dataset|hf-model DIR --repo user/name``: push a folder to Hugging Face.

The default is a dry run that prints the plan; ``--yes`` sends it.  The token is read from an
environment variable (``--token-env``, default ``HF_TOKEN``) and never printed.  See
``docs/publishing.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def add_publish_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``publish`` and its subcommands on the top-level parser."""
    publish = commands.add_parser(
        "publish",
        help="publish a dataset or model folder to the Hugging Face Hub (dry run by default)",
        description=(
            "Prints the plan (files, sizes, hashes, endpoints) unless --yes is given. The token "
            "comes from an environment variable only."
        ),
    )
    actions = publish.add_subparsers(dest="publish_command", required=True)
    for name, text in (
        ("hf-dataset", "a directory built by `vietquant training build` (manifest verified first)"),
        ("hf-model", "a model folder with a README.md model card"),
    ):
        sub = actions.add_parser(name, help=text)
        sub.add_argument("folder", type=Path)
        sub.add_argument("--repo", required=True, help="user-or-org/name")
        sub.add_argument("--private", action="store_true", help="create the repo as private")
        sub.add_argument(
            "--token-env", default="HF_TOKEN", help="environment variable with the token"
        )
        sub.add_argument("--revision", default="main", help="branch to commit to")
        sub.add_argument(
            "--endpoint", default=None, help="Hub URL (default https://huggingface.co)"
        )
        sub.add_argument("--message", help="commit message")
        sub.add_argument("--dry-run", action="store_true", help="print the plan only (the default)")
        sub.add_argument("--yes", action="store_true", help="send the requests")
        sub.add_argument("--json", action="store_true", help="print the plan as JSON")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_publish_command(args: argparse.Namespace) -> int:
    """Dispatch a publish subcommand; invalid input exits 2 with a short message."""
    import os

    from vietquant.publish import hf

    if args.yes and args.dry_run:
        return _fail("--yes and --dry-run exclude each other")
    try:
        make = hf.plan_dataset if args.publish_command == "hf-dataset" else hf.plan_model
        plan = make(
            args.folder, args.repo, private=args.private, revision=args.revision,
            endpoint=args.endpoint or hf.DEFAULT_ENDPOINT, message=args.message,
        )  # fmt: skip
        if not args.yes:
            if args.json:
                print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
            else:
                present = bool(os.environ.get(args.token_env, "").strip())
                print(hf.format_plan(plan, token_env=args.token_env, token_present=present))
                print("dry run: nothing was sent; add --yes to publish")
            return 0
        result = hf.execute(plan, hf.token_from_env(args.token_env))
    except OSError as exc:
        return _fail(f"{exc.filename or 'file'}: {exc.strerror}")
    except ValueError as exc:
        return _fail(str(exc) or "invalid input")
    print(json.dumps(result, indent=2) if args.json else f"published: {result['commit_url']}")
    return 0
