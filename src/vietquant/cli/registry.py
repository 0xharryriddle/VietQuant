"""``vietquant registry …``: a public, git-hostable registry of verified Research Cards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def add_registry_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``registry`` and its subcommands on the top-level parser."""
    from vietquant.card.badge import LEVELS
    from vietquant.card.model import KINDS, VERDICTS

    registry = commands.add_parser(
        "registry",
        help="a git-hostable registry of verified Research Cards, with a static site",
        description=(
            "Admit sealed Research Cards into a directory (cards/<id>.json plus index.json), "
            "verify it, record reproductions and build a static website. No server, no network."
        ),
    )
    actions = registry.add_subparsers(dest="registry_command", required=True)

    def where(p: argparse.ArgumentParser) -> None:
        p.add_argument("--registry", type=Path, required=True, metavar="DIR", help="registry dir")

    add = actions.add_parser("add", help="verify a card and add it to the registry")
    add.add_argument("card", type=Path, help="a card (.json, or .md/.html with embedded JSON)")
    where(add)
    add.add_argument("--by", default="", help="who adds the card (stored as given)")
    add.add_argument("--at", default="", help="when, ISO date or time (stored as given)")

    verify = actions.add_parser("verify", help="re-hash every card, the index and reproductions")
    where(verify)

    ls = actions.add_parser("list", help="list the cards")
    where(ls)
    ls.add_argument("--kind", choices=KINDS)
    ls.add_argument("--verdict", choices=VERDICTS)
    ls.add_argument("--badge", choices=LEVELS)
    ls.add_argument("--json", action="store_true", help="print the entries as JSON")

    site = actions.add_parser("site", help="build the static website")
    where(site)
    site.add_argument("--out", type=Path, required=True, metavar="DIR", help="output directory")
    site.add_argument(
        "--lang",
        choices=("en", "vi"),
        default="en",
        help="language of this tree: its own cards plus the benchmark cards. Build en into DIR "
        "and vi into DIR/vi so the language links resolve",
    )
    site.add_argument(
        "--base-url",
        metavar="URL",
        help="absolute URL where the English tree is hosted (https://host/registry/): adds "
        "canonical, hreflang and og:url links and points the VietQuant link at the docs",
    )
    site.add_argument(
        "--docs-url", metavar="URL", help="where the VietQuant documentation lives (a base URL)"
    )
    site.add_argument(
        "--leaderboard-url",
        metavar="URL",
        help="add a Leaderboard link to every page (absolute, or relative to index.html)",
    )

    rep = actions.add_parser(
        "reproduce", help="rerun a card's command and record whether the result hash matches"
    )
    where(rep)
    rep.add_argument("card_id", nargs="?", help="card id (default: every card)")
    rep.add_argument("--by", required=True, help="who reruns it")
    rep.add_argument("--at", required=True, help="when, ISO date or time")

    policy = actions.add_parser(
        "policy",
        help="preview the badges under the current badge policy; --apply rewrites the index",
        description=(
            "Show which badges in index.json would change if the index moved to the current "
            "badge policy, and why. Nothing is written unless --apply is given; card files and "
            "reproductions are never changed."
        ),
    )
    where(policy)
    policy.add_argument(
        "--apply", action="store_true", help="rewrite index.json under the current policy"
    )
    policy.add_argument("--json", action="store_true", help="print the changes as JSON")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_registry_command(args: argparse.Namespace) -> int:
    """Dispatch a registry subcommand; refusals and invalid input exit 2 with a short message."""
    from vietquant.card.model import CardError
    from vietquant.registry.store import RegistryError

    try:
        return _HANDLERS[args.registry_command](args)
    except (RegistryError, CardError) as exc:
        return _fail(str(exc))
    except OSError as exc:
        from vietquant.cli.common import _file_error

        return _fail(_file_error(exc))


def _add(args: argparse.Namespace) -> int:
    from vietquant.registry.store import add_card

    entry = add_card(args.registry, args.card, by=args.by, at=args.at)
    badges = ", ".join(entry["badges"]) or "none"
    print(f"added {entry['id']} (badges: {badges})")
    return 0


def _verify(args: argparse.Namespace) -> int:
    from vietquant.registry.store import badge_policy, list_cards, verify_registry

    problems = verify_registry(args.registry)
    if problems:
        for problem in problems:
            print(f"problem: {problem}", file=sys.stderr)
        print(f"registry {args.registry}: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    count = len(list_cards(args.registry))
    print(
        f"registry {args.registry}: {count} card(s) verified "
        f"(badges stored under {badge_policy(args.registry)})"
    )
    return 0


def _list(args: argparse.Namespace) -> int:
    from vietquant.registry.store import list_cards

    rows = list_cards(args.registry, kind=args.kind, verdict=args.verdict, badge=args.badge)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    for e in rows:
        badges = ",".join(e["badges"]) or "-"
        repro = e["reproductions"]
        print(
            f"{e['id']}  {e['kind']:<11} {e['verdict']:<13} badges={badges}  "
            f"repro={repro['match']}/{repro['match'] + repro['mismatch']}  {e['title']}"
        )
    if not rows:
        print("no cards match")
    return 0


def _site(args: argparse.Namespace) -> int:
    from vietquant.registry.site import build_site

    written = build_site(
        args.registry,
        args.out,
        lang=args.lang,
        base_url=args.base_url,
        docs_url=args.docs_url,
        leaderboard_url=args.leaderboard_url,
    )
    print(f"wrote {len(written)} files to {args.out} (open {args.out / 'index.html'})")
    return 0


def _reproduce(args: argparse.Namespace) -> int:
    from vietquant.registry.store import (
        NotReproducible,
        list_cards,
        record_reproduction,
        verify_registry,
    )

    problems = verify_registry(args.registry)
    if problems:
        return _fail(f"registry does not verify: {problems[0]}")
    ids = [args.card_id] if args.card_id else [e["id"] for e in list_cards(args.registry)]
    status = 0
    for card_id in ids:
        try:
            record = record_reproduction(args.registry, card_id, by=args.by, at=args.at)
        except NotReproducible as exc:
            print(f"{card_id}: {exc}")
            status = max(status, 0 if not args.card_id else 1)
            continue
        outcome = "match" if record["match"] else "MISMATCH"
        print(f"{card_id}: {outcome} via {record['method']}")
        if not record["match"]:
            status = 1
    return status


def _policy(args: argparse.Namespace) -> int:
    from vietquant.card.badge import POLICY
    from vietquant.registry.store import apply_badge_policy, badge_policy, preview_badge_policy

    before = badge_policy(args.registry)
    changes = (apply_badge_policy if args.apply else preview_badge_policy)(args.registry)
    if args.json:
        print(json.dumps(changes, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    print(f"registry {args.registry}: badges stored under {before}; current policy {POLICY}")
    for row in changes:
        old, new = ",".join(row["before"]) or "-", ",".join(row["after"]) or "-"
        print(f"{row['id']}: {old} -> {new}")
        for reason in row["reasons"]:
            print(f"  {reason}")
    count = len(changes)
    if args.apply:
        print(f"rewrote index.json under {POLICY}: {count} card(s) changed badges")
    else:
        print(f"{count} card(s) would change badges; nothing written (add --apply to rewrite)")
    return 0


_HANDLERS = {
    "add": _add,
    "verify": _verify,
    "list": _list,
    "site": _site,
    "reproduce": _reproduce,
    "policy": _policy,
}
