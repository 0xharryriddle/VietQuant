"""``vietquant layers``: the layer stack, its slots and components, and what is switched off.

``list`` prints the stack, ``show`` one layer or one slot, ``check`` verifies the import rules,
``profile`` prints the active profile, and ``disable`` / ``enable`` / ``top`` edit a profile file.
A profile takes effect when ``VIETQUANT_PROFILE`` points at it.  Exit codes: 0 ok, 1 a check
failed (an upward import, a plugin that does not load, an unknown name in the profile), 2 invalid
input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def add_layers_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``layers`` and its subcommands on the top-level parser."""
    top = commands.add_parser(
        "layers",
        help="the layer stack: slots, components, import rules, what is switched off",
        description=(
            "VietQuant is built in layers; a layer imports only itself and the layers below. "
            "Each layer owns slots, and every component of a slot can be plugged in or "
            "switched off."
        ),
    )
    act = top.add_subparsers(dest="layers_command")

    p = act.add_parser("list", help="the stack with its slots (default)")
    p.add_argument("--json", action="store_true")

    p = act.add_parser("show", help="one layer or one slot with its components")
    p.add_argument("name", metavar="LAYER|SLOT")
    p.add_argument("--json", action="store_true")

    p = act.add_parser("check", help="verify that no module imports a higher layer")
    p.add_argument("--json", action="store_true")

    p = act.add_parser("profile", help="the active profile (VIETQUANT_PROFILE and friends)")
    p.add_argument("--json", action="store_true")

    for name, text in (
        ("disable", "switch components off in a profile file"),
        ("enable", "switch components back on in a profile file"),
    ):
        p = act.add_parser(name, help=text)
        p.add_argument("components", nargs="+", metavar="SLOT:NAME")
        p.add_argument("--profile", type=Path, required=True, metavar="FILE")

    p = act.add_parser("top", help="set the top layer of a profile file (all = whole stack)")
    p.add_argument("layer", metavar="LAYER|all")
    p.add_argument("--profile", type=Path, required=True, metavar="FILE")


def run_layers_command(args: argparse.Namespace) -> int:
    """Dispatch a ``layers`` subcommand; invalid input exits 2 with a short message."""
    from vietquant import layers
    from vietquant.plugins import PluginError

    handler = _HANDLERS[args.layers_command or "list"]
    try:
        return handler(args)
    except (layers.LayerError, PluginError) as exc:
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2


def _emit(document: Any) -> None:
    print(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True))


def _state(enabled: bool) -> str:
    return "on" if enabled else "off"


def _list(args: argparse.Namespace) -> int:
    from vietquant import layers

    document = layers.describe(components=True)
    if getattr(args, "json", False):
        _emit(document)
        return 0
    for item in document["layers"]:
        print(f"{item['order']}  {item['id']:<11} {_state(item['enabled']):<4} {item['title']}")
        print(f"   packages: {', '.join(item['packages'])}")
        if item["modules"]:
            print(f"   bridge modules: {', '.join(item['modules'])}")
        for entry in item["slots"]:
            rows = entry.get("components")
            if rows is None:
                print(f"   slot {entry['id']}")
                continue
            off = sum(not row["enabled"] for row in rows)
            extra = sum(row["source"] != "builtin" for row in rows)
            note = _count(len(rows))
            if extra:
                note += f", {extra} plugged in"
            if off:
                note += f", {off} off"
            print(f"   slot {entry['id']:<24} {note}")
    return 0


def _count(n: int) -> str:
    return f"{n} component" if n == 1 else f"{n} components"


def _show(args: argparse.Namespace) -> int:
    from vietquant import layers

    if args.name in layers.SLOTS:
        return _show_slot(args, args.name)
    item = layers.layer(args.name)
    described = layers.describe(components=True)
    document = next(x for x in described["layers"] if x["id"] == item.id)
    if args.json:
        _emit(document)
        return 0
    print(f"{item.order}  {item.id}  ({_state(document['enabled'])})  {item.title}")
    print(item.role)
    print(f"packages: {', '.join(item.packages)}")
    if item.modules:
        print(f"bridge modules: {', '.join(item.modules)}")
    for entry in document["slots"]:
        rows = entry.get("components")
        print(f"slot {entry['id']}" + ("" if rows is None else f": {_count(len(rows))}"))
    return 0


def _show_slot(args: argparse.Namespace, slot_id: str) -> int:
    from vietquant import layers

    registry = layers.slot(slot_id)
    rows = [info.as_dict() for info in registry.describe()]
    document = {
        "id": slot_id,
        "layer": layers.slot_layer(slot_id).id,
        "kind": registry.kind,
        "group": registry.group,
        "expects": registry.expected,
        "usage": registry.usage,
        "components": rows,
    }
    if args.json:
        _emit(document)
    else:
        print(f"slot {slot_id}  (layer {document['layer']})")
        print(f"a name resolves to: {registry.expected}")
        if registry.usage:
            print(f"used as: {registry.usage}")
        print(f"entry-point group: {registry.group}")
        width = max((len(row["name"]) for row in rows), default=4)
        for row in rows:
            note = "" if row["status"] == "ok" else f"  [{row['error']}]"
            print(
                f"  {row['name']:<{width}}  {_state(row['enabled']):<3}  "
                f"{row['source']:<12} {row['target']}{note}"
            )
    return 1 if any(row["status"] != "ok" for row in rows) else 0


def _check(args: argparse.Namespace) -> int:
    from vietquant import layers

    problems = layers.check_imports()
    if args.json:
        _emit({"ok": not problems, "problems": problems, "deferred": layers.DEFERRED})
    elif problems:
        for line in problems:
            print(line)
    else:
        reached = sum(len(targets) for targets in layers.DEFERRED.values())
        print(
            "ok: no module imports a higher layer at module level; "
            f"{reached} deferred upward imports in {len(layers.DEFERRED)} modules, all listed"
        )
    return 1 if problems else 0


def _profile(args: argparse.Namespace) -> int:
    from vietquant import layers

    active = layers.profile()
    unknown = active.unknown()
    if args.json:
        _emit({**active.as_dict(), "unknown": unknown})
    else:
        print(f"top layer: {active.top_layer or 'all'}")
        if not active.disabled:
            print("switched off: nothing")
        for slot_id, names in active.disabled.items():
            print(f"switched off in {slot_id}: {', '.join(sorted(names))}")
        for item in unknown:
            print(f"unknown: {item}")
    return 1 if unknown else 0


def _load(path: Path) -> Any:
    from vietquant import layers

    return layers.load_profile(path) if path.exists() else layers.Profile()


def _switch(args: argparse.Namespace) -> int:
    from vietquant import layers

    enabled = args.layers_command == "enable"
    current = _load(args.profile)
    for slot_id, names in layers.parse_components(",".join(args.components)).items():
        known = layers.slot(slot_id).known()
        for name in sorted(names):
            if name not in known:
                raise layers.LayerError(f"slot {slot_id!r} has no component {name!r}")
            current = current.with_component(slot_id, name, enabled=enabled)
    layers.save_profile(args.profile, current)
    print(f"wrote {args.profile}; use it with VIETQUANT_PROFILE={args.profile}")
    return 0


def _top(args: argparse.Namespace) -> int:
    from vietquant import layers

    current = _load(args.profile)
    top = None if args.layer == "all" else layers.layer(args.layer).id
    layers.save_profile(args.profile, layers.Profile(top, current.disabled))
    print(f"wrote {args.profile}; use it with VIETQUANT_PROFILE={args.profile}")
    return 0


_HANDLERS = {
    "list": _list,
    "show": _show,
    "check": _check,
    "profile": _profile,
    "disable": _switch,
    "enable": _switch,
    "top": _top,
}
