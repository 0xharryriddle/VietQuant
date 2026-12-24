"""Load, validate and render the packaged agent skills.

Each skill is a folder under ``vietquant/agents/skills/<name>/`` with a ``SKILL.md`` in the open
Agent Skills format (https://agentskills.io/specification): YAML front matter with ``name`` and
``description``, then Markdown instructions, plus optional files under ``references/``.

The front matter is read by a strict reader of the flat subset the format needs: ``key: value``
lines whose plain values contain no ``: `` or `` #`` (so any YAML parser reads them the same
way), or double-quoted values.  :func:`validate` enforces the format's limits: ``name`` of 1 to
64 lowercase letters, digits and single hyphens that equals the folder name, ``description`` of 1
to 1024 characters, ``compatibility`` of at most 500.

One skill holds a rule table that must not drift: the marker ``<!-- vietquant:vn-rules-table -->``
in ``vietquant-vn-market`` is replaced on render by a table generated from
:mod:`vietquant.markets`, so the numbers always come from the installed registry.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from importlib import resources
from importlib.resources.abc import Traversable

__all__ = [
    "NAME_MAX",
    "VN_RULES_MARKER",
    "AgentSkillError",
    "Skill",
    "get_skill",
    "list_skills",
    "parse_front_matter",
    "skill_names",
    "render_files",
    "validate",
    "vn_rules_table",
]

NAME_MAX = 64
DESCRIPTION_MAX = 1024
COMPATIBILITY_MAX = 500
KNOWN_KEYS = frozenset(
    {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
)
VN_RULES_MARKER = "<!-- vietquant:vn-rules-table -->"
_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_UNSAFE_START = tuple("\"'[]{}>|*&!%@`#,")
_INDICATORS = ("- ", "? ", ": ")


class AgentSkillError(ValueError):
    """A skill is malformed, unknown, or cannot be installed; the message names the problem."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    meta: dict[str, str]
    body: str  # Markdown after the front matter, as packaged
    files: dict[str, str]  # relative path to packaged text, SKILL.md first

    @property
    def references(self) -> dict[str, str]:
        return {p: t for p, t in self.files.items() if p != "SKILL.md"}


def parse_front_matter(text: str, where: str = "SKILL.md") -> tuple[dict[str, str], str]:
    """Split ``text`` into the flat front-matter mapping and the Markdown body."""
    if not text.startswith("---\n"):
        raise AgentSkillError(f"{where}: must start with a '---' front-matter line")
    end = text.find("\n---\n", 3)
    if end == -1:
        raise AgentSkillError(f"{where}: front matter is not closed by a '---' line")
    meta: dict[str, str] = {}
    for number, line in enumerate(text[4:end].splitlines(), 2):
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep or key != key.strip() or not key or " " in key:
            raise AgentSkillError(f"{where}:{number}: expected 'key: value'")
        value = value.strip()
        if key in meta:
            raise AgentSkillError(f"{where}:{number}: duplicate key {key!r}")
        if value.startswith('"'):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                raise AgentSkillError(f"{where}:{number}: invalid quoted value") from None
            if not isinstance(parsed, str):
                raise AgentSkillError(f"{where}:{number}: invalid quoted value")
            value = parsed
        elif (
            value.startswith(_UNSAFE_START)
            or value.startswith(_INDICATORS)
            or value in ("-", "?", ":")
            or ": " in value
            or " #" in value
        ):
            raise AgentSkillError(
                f"{where}:{number}: plain value of {key!r} is ambiguous YAML; double-quote it"
            )
        meta[key] = value
    return meta, text[end + 5 :].lstrip("\n")


def validate(skill: Skill, folder: str | None = None) -> list[str]:
    """Problems against the Agent Skills format (empty when the skill is valid)."""
    problems: list[str] = []
    meta = skill.meta
    for key in meta:
        if key not in KNOWN_KEYS:
            problems.append(f"unknown front-matter key {key!r}")
    name = meta.get("name", "")
    if not name:
        problems.append("name is required")
    else:
        if len(name) > NAME_MAX:
            problems.append(f"name is longer than {NAME_MAX} characters")
        if not _NAME.match(name):
            problems.append("name must be lowercase letters, digits and single hyphens")
        if folder is not None and name != folder:
            problems.append(f"name {name!r} must equal its folder {folder!r}")
    description = meta.get("description", "")
    if not description.strip():
        problems.append("description is required")
    elif len(description) > DESCRIPTION_MAX:
        problems.append(f"description is longer than {DESCRIPTION_MAX} characters")
    if len(meta.get("compatibility", "")) > COMPATIBILITY_MAX:
        problems.append(f"compatibility is longer than {COMPATIBILITY_MAX} characters")
    if not skill.body.strip():
        problems.append("instructions are empty")
    if skill.body.count("\n") + 1 > 500:
        problems.append("SKILL.md body is longer than 500 lines; move detail to references/")
    return problems


def _root() -> Traversable:
    return resources.files("vietquant.agents").joinpath("skills")


def _collect(folder: Traversable, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in sorted(folder.iterdir(), key=lambda e: e.name):
        if entry.name.startswith((".", "__")):
            continue
        if entry.is_dir():
            out.update(_collect(entry, f"{prefix}{entry.name}/"))
        elif entry.name.endswith(".md"):
            out[f"{prefix}{entry.name}"] = entry.read_text(encoding="utf-8")
    return out


@lru_cache(maxsize=1)
def _load() -> dict[str, Skill]:
    skills: dict[str, Skill] = {}
    for folder in sorted(_root().iterdir(), key=lambda e: e.name):
        if not folder.is_dir() or folder.name.startswith((".", "__")):
            continue
        files = _collect(folder)
        if "SKILL.md" not in files:
            raise AgentSkillError(f"skill folder {folder.name!r} has no SKILL.md")
        meta, body = parse_front_matter(files["SKILL.md"], f"{folder.name}/SKILL.md")
        ordered = {"SKILL.md": files.pop("SKILL.md"), **files}
        skill = Skill(meta.get("name", ""), meta.get("description", ""), meta, body, ordered)
        problems = validate(skill, folder.name)
        if problems:
            raise AgentSkillError(f"{folder.name}/SKILL.md: " + "; ".join(problems))
        skills[skill.name] = skill
    return skills


def list_skills() -> list[Skill]:
    """Every packaged skill, sorted by name."""
    return list(_load().values())


def skill_names() -> tuple[str, ...]:
    return tuple(_load())


def get_skill(name: str) -> Skill:
    skills = _load()
    if name not in skills:
        raise AgentSkillError(f"unknown skill {name!r}; choose from {', '.join(skills)}")
    return skills[name]


# ---------------------------------------------------------------------- generated rule table


def _plain(value: Decimal | int) -> str:
    return format(Decimal(value).normalize(), "f")


def _thousands(value: Decimal | int) -> str:
    number = Decimal(value).normalize()
    return f"{number:,.0f}" if number == number.to_integral_value() else f"{number:,f}"


def _percent(value: Decimal | None) -> str:
    return "—" if value is None else f"±{_plain(value * 100)}%"


def _ladder(rules) -> str:  # type: ignore[no-untyped-def]
    steps = rules.ticks.steps
    if len(steps) == 1:
        return _plain(steps[0][1])
    return "; ".join(f"from {_thousands(bound)}: {_plain(tick)}" for bound, tick in steps)


_PHASE_WORDS = {
    "opening_auction": "ATO",
    "continuous": "continuous",
    "closing_auction": "ATC",
    "post_close": "after-hours (PLO)",
}


def vn_rules_table() -> str:
    """Markdown rule tables of the four Vietnamese venues, read from :mod:`vietquant.markets`."""
    from vietquant.markets import get_market, get_rulebook
    from vietquant.markets.rulebook import halt_status

    ids = ("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f")
    rules = [get_market(i) for i in ids]
    # a venue whose rulebook ended (HNX shares after 2026-12-23) is labelled and explained
    status = [halt_status(get_rulebook(i)) for i in ids]
    labels = tuple(
        f"{name} (no orders from {s['suspended_from']})" if s["suspended"] else name
        for name, s in zip(("HOSE", "HNX", "UPCoM", "VN30F"), status, strict=True)
    )

    def settlement(r) -> str:  # type: ignore[no-untyped-def]
        if r.margin is not None:
            return "daily mark-to-market"
        return f"T+{r.settlement_days}"

    def fees(r) -> str:  # type: ignore[no-untyped-def]
        f = r.fees
        parts = []
        if f.commission_bps:
            parts.append(f"{_plain(f.commission_bps)} bps commission")
        if f.sell_tax_bps:
            parts.append(f"{_plain(f.sell_tax_bps)} bps sale tax")
        if f.per_contract:
            parts.append(f"{_thousands(f.per_contract)} VND per contract")
        return ", ".join(parts) or "none"

    def cap(r) -> str:  # type: ignore[no-untyped-def]
        return "not stated" if r.max_order_quantity is None else _thousands(r.max_order_quantity)

    rows: list[tuple[str, list[str]]] = [
        ("Daily price band", [_percent(r.band.pct if r.band else None) for r in rules]),
        (
            "Wide band (first day, after a long suspension)",
            [_percent(r.wide_band.pct if r.wide_band else None) for r in rules],
        ),
        ("Tick size (VND; index points for VN30F)", [_ladder(r) for r in rules]),
        ("Lot size", [_thousands(r.lot_size) for r in rules]),
        ("Odd lots (1-99)", ["separate board" if r.odd_lot_allowed else "no" for r in rules]),
        ("Max quantity per order", [cap(r) for r in rules]),
        ("Settlement", [settlement(r) for r in rules]),
        ("Short selling", ["allowed" if r.allow_short else "not allowed" for r in rules]),
        ("Order types", [", ".join(r.order_types) or "—" for r in rules]),
        ("Default costs", [fees(r) for r in rules]),
        (
            "Initial margin; multiplier",
            [
                f"{_percent(r.margin).replace('±', '')}; {_thousands(r.multiplier)} VND per point"
                if r.margin is not None
                else "—"
                for r in rules
            ],
        ),
    ]
    lines = [
        "## Rule table (generated from `vietquant.markets`)",
        "",
        "| Rule | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(labels),
    ]
    lines += [f"| {name} | " + " | ".join(cells) + " |" for name, cells in rows]
    lines += ["", *(f"Ended: {s['halt_reason']}." for s in status if s["suspended"])]
    lines += ["", "Sessions (Vietnam time, regular days):", ""]
    for label, r in zip(labels, rules, strict=True):
        parts = [
            f"{_PHASE_WORDS[s.phase.value]} {s.start:%H:%M}-{s.end:%H:%M}"
            for s in r.calendar.regular
            if s.phase.value in _PHASE_WORDS
        ]
        lines.append(f"- {label}: " + "; ".join(parts))
    lines += [
        "",
        "Holidays and the lunar calendar come from `vietquant.markets.vn_calendar`; the trading "
        "calendar skips weekends and public holidays.",
    ]
    return "\n".join(lines)


def render_files(skill: Skill) -> dict[str, str]:
    """The skill's files as installed: the rule-table marker replaced, nothing else changed."""
    out = dict(skill.files)
    for path, text in out.items():
        if VN_RULES_MARKER in text:
            out[path] = text.replace(VN_RULES_MARKER, vn_rules_table())
    return out
