"""``vietquant product make CARD --as thread|article|video-brief|paper|pitch --out FILE``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vietquant.products.adapters import ProductError, product_adapter, product_kinds

_SUFFIX_FORMAT = {".json": "json", ".md": "md", ".txt": "txt", ".html": "html", ".htm": "html"}


def _kind(value: str) -> str:
    try:
        product_adapter(value)
    except ProductError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def add_product_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``product`` and its subcommands on the top-level parser."""
    product = commands.add_parser(
        "product",
        help="turn a Research Card into a thread, article, video brief, paper config or pitch",
        description=(
            "Every product is built from one Research Card, takes its numbers from the card, "
            "passes the compliance lint and is deterministic. Results are statistics, not advice."
        ),
    )
    actions = product.add_subparsers(dest="product_command", required=True)
    make = actions.add_parser("make", help="make one product from a card")
    make.add_argument("card", type=Path, help="Research Card (.json, .md or .html)")
    make.add_argument(
        "--as",
        dest="kind",
        required=True,
        type=_kind,
        metavar="{" + ",".join(product_kinds()) + "}",
        help="product to make",
    )
    make.add_argument(
        "--out", type=Path, help="output file; the suffix picks the format (default: print)"
    )
    make.add_argument("--lang", choices=("vi", "en"), help="must equal the card language")
    make.add_argument(
        "--as-of", help="data date YYYY-MM-DD (default: end of the card's data period)"
    )
    make.add_argument("--template", default="explainer", help="video-brief template")
    make.add_argument("--platform", default="generic", help="video-brief platform")
    make.add_argument("--theme", default="dark", help="video-brief theme")
    make.add_argument("--target-seconds", type=float, help="video-brief target length")
    make.add_argument("--provider", help="paper: provider to paper-trade on (default: replay)")
    make.add_argument("--symbols", help="paper: comma-separated provider symbols")
    make.add_argument("--instruments", help="paper: comma-separated VENUE:SYMBOL ids")
    make.add_argument("--duration", type=int, help="paper: stop after N seconds")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def _split(value: str | None) -> list[str] | None:
    return [x.strip() for x in value.split(",") if x.strip()] if value else None


def run_product_command(args: argparse.Namespace) -> int:
    """Dispatch a product subcommand; invalid input exits 2 with a short message."""
    from vietquant.card.model import load_card, verify_card
    from vietquant.products.adapters import make_product

    try:
        card = load_card(args.card)
        problems = verify_card(card)
        if problems:
            return _fail(f"{args.card}: card fails its hash check ({problems[0]})")
        fmt = None
        if args.out is not None:
            suffix = args.out.suffix.lower()
            if suffix not in _SUFFIX_FORMAT:
                return _fail(f"--out {args.out}: use a .json, .md, .txt or .html file")
            fmt = _SUFFIX_FORMAT[suffix]
            if args.kind == "thread" and fmt == "md":
                fmt = "txt"
        options: dict[str, object] = {}
        if args.kind == "video-brief":
            options.update(
                template=args.template, platform=args.platform, theme=args.theme,
                target_seconds=args.target_seconds,
            )  # fmt: skip
        elif args.kind == "paper":
            options.update(
                provider=args.provider, symbols=_split(args.symbols),
                instruments=_split(args.instruments), duration_s=args.duration,
            )  # fmt: skip
        else:
            options["lang"] = args.lang
        text = make_product(
            card, args.kind, fmt=fmt, as_of=args.as_of, base_dir=args.card.parent, **options
        )
        if args.out is None:
            print(text, end="")
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
            print(f"wrote {args.out}")
        return 0
    except OSError as exc:
        return _fail(f"{exc.filename or 'file'}: {exc.strerror}")
    except ValueError as exc:
        return _fail(str(exc) or "invalid input")
