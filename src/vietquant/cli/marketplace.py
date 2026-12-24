"""``vietquant marketplace …``: a verified index of third-party plugin packages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def add_marketplace_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``marketplace`` and its subcommands on the top-level parser."""
    market = commands.add_parser(
        "marketplace",
        help="index of third-party plugin packages: verify hashes and signatures, plan installs",
        description=(
            "Work with a JSON index of VietQuant plugin packages. Nothing here downloads or "
            "installs: plugins run in-process with full permissions and no sandbox, so you "
            "fetch, verify and install them yourself."
        ),
    )
    actions = market.add_subparsers(dest="marketplace_command", required=True)

    def index_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--index", type=Path, required=True, metavar="FILE", help="index JSON file")

    idx = actions.add_parser("index", help="add a built wheel or sdist to an index")
    idx.add_argument("artifact", type=Path, help="wheel (.whl) or sdist (.tar.gz)")
    index_arg(idx)
    idx.add_argument("--url", required=True, help="https URL where the artifact is published")
    idx.add_argument("--source", required=True, help="https URL of the source repository")
    idx.add_argument("--author", default="", help="default: the artifact's metadata")
    idx.add_argument("--license", default="", help="default: the artifact's metadata")
    idx.add_argument("--signature", type=Path, metavar="SIG", help="ssh-keygen -Y sign output")
    idx.add_argument("--principal", default="", help="identity in readers' allowed_signers")

    ver = actions.add_parser("verify", help="check a downloaded artifact against its entry")
    ver.add_argument("name")
    index_arg(ver)
    ver.add_argument("--artifact", type=Path, required=True, help="the downloaded file")
    ver.add_argument("--version", help="default: the latest version in the index")
    ver.add_argument(
        "--allowed-signers", type=Path, metavar="FILE", help="OpenSSH allowed_signers file"
    )
    ver.add_argument("--require-signature", action="store_true", help="fail when unsigned")
    ver.add_argument("--json", action="store_true", help="print the report as JSON")

    ls = actions.add_parser("list", help="list the packages in an index")
    index_arg(ls)
    ls.add_argument("--json", action="store_true")

    show = actions.add_parser("show", help="print one index entry")
    show.add_argument("name")
    index_arg(show)
    show.add_argument("--version")

    plan = actions.add_parser("install-plan", help="print the hash-pinned install commands")
    plan.add_argument("name")
    index_arg(plan)
    plan.add_argument("--version")
    plan.add_argument("--installer", choices=("uv", "pip", "both"), default="both")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_marketplace_command(args: argparse.Namespace) -> int:
    """Dispatch a marketplace subcommand; invalid input exits 2 with a short message."""
    from vietquant.marketplace import MarketplaceError

    try:
        return _HANDLERS[args.marketplace_command](args)
    except MarketplaceError as exc:
        return _fail(str(exc))
    except OSError as exc:
        from vietquant.cli.common import _file_error

        return _fail(_file_error(exc))


def _index(args: argparse.Namespace) -> int:
    from vietquant.marketplace import add_entry, make_entry

    entry = make_entry(
        args.artifact,
        url=args.url,
        source=args.source,
        author=args.author,
        license=args.license,
        signature_file=args.signature,
        principal=args.principal,
    )
    add_entry(args.index, entry)
    signed = "signed" if "signature" in entry else "unsigned"
    print(f"indexed {entry['name']} {entry['version']} ({signed}) in {args.index}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    from vietquant.marketplace import find_entry, load_index, verify_artifact

    entry = find_entry(load_index(args.index), args.name, args.version)
    report = verify_artifact(
        entry,
        args.artifact,
        allowed_signers=args.allowed_signers,
        require_signature=args.require_signature,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0 if report.ok else 1
    sig = report.signature
    print(f"{report.name} {report.version}")
    sha_state = "ok" if report.sha256_actual == report.sha256_expected else "MISMATCH"
    print(f"sha256:    {sha_state} ({report.sha256_actual})")
    print(f"signature: {sig.status} ({sig.detail})")
    for problem in report.problems:
        print(f"problem: {problem}", file=sys.stderr)
    if report.ok:
        print("verified: install only if you trust this publisher; plugins are not sandboxed")
    return 0 if report.ok else 1


def _list(args: argparse.Namespace) -> int:
    from vietquant.marketplace import load_index

    entries = load_index(args.index)
    if args.json:
        print(json.dumps(entries, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    for e in entries:
        groups = ",".join(g.removeprefix("vietquant.") for g in e["entry_points"])
        signed = "signed" if "signature" in e else "unsigned"
        print(f"{e['name']:<32} {e['version']:<12} {signed:<9} {groups}  {e['summary']}".rstrip())
    if not entries:
        print("the index is empty")
    return 0


def _show(args: argparse.Namespace) -> int:
    from vietquant.marketplace import find_entry, load_index

    entry = find_entry(load_index(args.index), args.name, args.version)
    print(json.dumps(entry, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _plan(args: argparse.Namespace) -> int:
    from vietquant.marketplace import find_entry, install_plan, load_index

    entry = find_entry(load_index(args.index), args.name, args.version)
    print(install_plan(entry, index_file=str(args.index), installer=args.installer), end="")
    return 0


_HANDLERS = {
    "index": _index,
    "verify": _verify,
    "list": _list,
    "show": _show,
    "install-plan": _plan,
}
