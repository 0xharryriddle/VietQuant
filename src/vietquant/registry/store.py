"""A public research registry: a directory of verified Research Cards you can host with git.

Layout (everything is plain JSON, sorted and byte-stable for equal inputs)::

    registry/
      index.json            one entry per card, sorted by id, with the badges each earned
      cards/<id>.json       the sealed card exactly as :meth:`ResearchCard.to_json` writes it
      reproductions.jsonl   append-only: who reran which card, when, and whether the hash matched

Admission is strict.  :func:`add_card` refuses a card that is unsealed or whose hashes do not
verify, and a card whose title, claim or limits contain advisory or promise wording.  An id never
changes meaning: adding a different card under an id that exists is an error.
:func:`verify_registry` re-hashes everything and reports every problem it finds.

Reproductions are recorded, not trusted: the record carries the expected and the obtained
``result_sha256`` and ``verify`` checks that ``match`` agrees with them.  Who and when are
arguments (no wall clock is read), so a registry rebuilt from the same inputs is identical.

Honest limits: a registry proves a card was not edited after sealing and that reruns matched; it
does not prove the method is right, and a reproducer's name is as trustworthy as whoever commits
to the registry.  Rerunning needs the same data the card was made with.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vietquant.card.badge import LEVELS, evaluate
from vietquant.card.model import CardError, ResearchCard, load_card, verify_card

__all__ = [
    "SCHEMA",
    "NotReproducible",
    "RegistryError",
    "ReproResult",
    "add_card",
    "card_badges",
    "list_cards",
    "load_registry_card",
    "read_reproductions",
    "record_reproduction",
    "reproduce_card",
    "verify_registry",
]

SCHEMA = "vietquant.registry/1"
_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_WHO = re.compile(r"^[^\x00-\x1f\x7f]{1,80}$")
_WHEN = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?$")
_HASH = re.compile(r"^[0-9a-f]{64}$")
_REPRO_KEYS = (
    "card_id",
    "by",
    "at",
    "method",
    "command",
    "expected_result_sha256",
    "got_result_sha256",
    "match",
)
_ENTRY_FROM_CARD = ("title", "kind", "verdict", "lang", "claim", "result_sha256", "card_sha256")


class RegistryError(ValueError):
    """A card is refused, or the registry is malformed or fails verification."""


class NotReproducible(RegistryError):
    """The card's command cannot be rerun here; nothing is recorded."""


# ------------------------------------------------------------------------------------ files


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _canonical(card: ResearchCard) -> str:
    """The one text a card is stored as, whatever format it was read from (keys sorted)."""
    return _dump(card.to_dict())


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cards_dir(root: Path) -> Path:
    return root / "cards"


def _check_id(card_id: str) -> str:
    if not isinstance(card_id, str) or not _ID.match(card_id):
        raise RegistryError(f"card id {card_id!r}: lower-case letters, digits, '.', '_' or '-'")
    return card_id


def _check_who(value: str, field: str, *, required: bool) -> str:
    if not value and not required:
        return ""
    if not isinstance(value, str) or not _WHO.match(value.strip()):
        raise RegistryError(f"{field}: 1 to 80 printable characters")
    return value.strip()


def _check_when(value: str, field: str, *, required: bool) -> str:
    if not value and not required:
        return ""
    if not isinstance(value, str) or not _WHEN.match(value.strip()):
        raise RegistryError(f"{field}: an ISO date or time such as 2026-12-03 or 2026-12-03T09:30Z")
    return value.strip()


def _read_index(root: Path) -> dict[str, dict[str, Any]]:
    path = root / "index.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise RegistryError(f"{path}: unreadable index ({exc})") from None
    if (
        not isinstance(raw, dict)
        or raw.get("schema") != SCHEMA
        or not isinstance(raw.get("cards"), list)
    ):
        raise RegistryError(f"{path}: not a {SCHEMA} index")
    out: dict[str, dict[str, Any]] = {}
    for entry in raw["cards"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise RegistryError(f"{path}: every entry needs an id")
        if entry["id"] in out:
            raise RegistryError(f"{path}: duplicate id {entry['id']}")
        out[entry["id"]] = entry
    return out


def read_reproductions(root: Path | str, card_id: str | None = None) -> list[dict[str, Any]]:
    """Reproduction records in file order, optionally only those of ``card_id``."""
    path = Path(root) / "reproductions.jsonl"
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            raise RegistryError(f"{path}:{number}: invalid JSON") from None
        if not isinstance(rec, dict):
            raise RegistryError(f"{path}:{number}: expected an object")
        if card_id is None or rec.get("card_id") == card_id:
            records.append(rec)
    return records


def _card_from_file(path: Path) -> ResearchCard:
    try:
        return load_card(path)
    except (OSError, UnicodeError) as exc:
        raise RegistryError(f"{path}: cannot read ({exc})") from None
    except CardError as exc:
        raise RegistryError(str(exc)) from None


def _entry(card: ResearchCard, text: str, meta: Mapping[str, Any], repros: list[dict]) -> dict:
    badges = evaluate(card, reproductions=repros, added_by=str(meta.get("added_by", "")))
    return {
        "id": card.id,
        "title": card.title,
        "kind": card.kind,
        "verdict": card.verdict,
        "lang": card.lang,
        "claim": card.claim,
        "tags": list(card.tags),
        "result_sha256": card.result_sha256,
        "card_sha256": card.card_sha256,
        "file_sha256": _sha(text),
        "added_by": str(meta.get("added_by", "")),
        "added_at": str(meta.get("added_at", "")),
        "badges": [lv for lv in LEVELS if badges[lv].earned],
        "reproductions": {
            "match": sum(1 for r in repros if r.get("match") is True),
            "mismatch": sum(1 for r in repros if r.get("match") is False),
        },
    }


def _write_index(root: Path, entries: Mapping[str, dict[str, Any]]) -> None:
    body = {"schema": SCHEMA, "cards": [entries[k] for k in sorted(entries)]}
    (root / "index.json").write_text(_dump(body), encoding="utf-8")


def _refresh(root: Path) -> dict[str, dict[str, Any]]:
    """Recompute every entry (badges, reproduction counts) from the card files on disk."""
    old = _read_index(root)
    repros = read_reproductions(root)
    entries: dict[str, dict[str, Any]] = {}
    for card_id, entry in old.items():
        text = (_cards_dir(root) / f"{_check_id(card_id)}.json").read_text(encoding="utf-8")
        card = _card_from_file(_cards_dir(root) / f"{card_id}.json")
        mine = [r for r in repros if r.get("card_id") == card_id]
        entries[card_id] = _entry(card, text, entry, mine)
    _write_index(root, entries)
    return entries


# ------------------------------------------------------------------------------------- add


def _advice_issues(card: ResearchCard) -> list[str]:
    from vietquant.studio.textcheck import compliance_issues

    issues: list[str] = []
    for field, text in (
        ("title", card.title),
        ("claim", card.claim),
        *((f"limits[{i}]", x) for i, x in enumerate(card.limits)),
    ):
        issues += [f"{field}: {i}" for i in compliance_issues(text, card.lang)]
    return issues


def add_card(
    root: Path | str, source: Path | str | ResearchCard, *, by: str = "", at: str = ""
) -> dict[str, Any]:
    """Admit one card and return its index entry.

    Refused (``RegistryError``): unsealed or tampered cards, advisory wording in the title,
    claim or limits, and an id already taken by a different card.  Adding the identical card
    again changes nothing.  ``by`` and ``at`` (an ISO date or time) are stored as given.
    """
    root = Path(root)
    by = _check_who(by, "by", required=False)
    at = _check_when(at, "at", required=False)
    card = source if isinstance(source, ResearchCard) else _card_from_file(Path(source))
    label = "card" if isinstance(source, ResearchCard) else str(source)
    problems = verify_card(card)
    if problems:
        raise RegistryError(f"{label}: refused, {'; '.join(problems)}")
    issues = _advice_issues(card)
    if issues:
        raise RegistryError(f"{label}: refused, advisory wording: " + "; ".join(issues))
    text = _canonical(card)
    target = _cards_dir(root) / f"{card.id}.json"
    entries = _read_index(root)
    if target.is_file():
        stored = _card_from_file(target)
        if stored.card_sha256 != card.card_sha256:
            raise RegistryError(
                f"{label}: id {card.id} is already registered with different content; "
                "ids are never overwritten"
            )
        if card.id in entries:
            return entries[card.id]  # the same card again (cost aside): nothing changes
    elif card.id in entries:
        raise RegistryError(f"{label}: index lists {card.id} but its file is missing")
    _cards_dir(root).mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    entries[card.id] = _entry(card, text, {"added_by": by, "added_at": at}, [])
    _write_index(root, entries)
    return entries[card.id]


# --------------------------------------------------------------------------------- queries


def list_cards(
    root: Path | str,
    *,
    kind: str | None = None,
    verdict: str | None = None,
    badge: str | None = None,
) -> list[dict[str, Any]]:
    """Index entries (sorted by id) matching every given filter."""
    if badge is not None and badge not in LEVELS:
        raise RegistryError(f"badge: one of {', '.join(LEVELS)}")
    rows = [dict(e) for _, e in sorted(_read_index(Path(root)).items())]
    return [
        e
        for e in rows
        if (kind is None or e.get("kind") == kind)
        and (verdict is None or e.get("verdict") == verdict)
        and (badge is None or badge in e.get("badges", []))
    ]


def load_registry_card(root: Path | str, card_id: str) -> ResearchCard:
    path = _cards_dir(Path(root)) / f"{_check_id(card_id)}.json"
    if not path.is_file():
        raise RegistryError(f"card {card_id}: not in this registry")
    return _card_from_file(path)


def card_badges(root: Path | str, card_id: str) -> dict[str, Any]:
    """Badge outcomes of one registered card (see :func:`vietquant.card.badge.evaluate`)."""
    root = Path(root)
    entry = _read_index(root).get(card_id)
    if entry is None:
        raise RegistryError(f"card {card_id}: not in this registry")
    return evaluate(
        load_registry_card(root, card_id),
        reproductions=read_reproductions(root, card_id),
        added_by=str(entry.get("added_by", "")),
    )


# ------------------------------------------------------------------------------------ verify


def verify_registry(root: Path | str) -> list[str]:
    """Every problem found re-hashing the registry (empty: it is intact)."""
    root = Path(root)
    if not (root / "index.json").is_file():
        return [f"{root}: no index.json (not a registry, or empty)"]
    problems: list[str] = []
    try:
        entries = _read_index(root)
        repros = read_reproductions(root)
    except RegistryError as exc:
        return [str(exc)]
    raw_index = (root / "index.json").read_text(encoding="utf-8")
    ids = [e["id"] for e in json.loads(raw_index)["cards"]]
    if ids != sorted(ids):
        problems.append("index.json: entries are not sorted by id")
    cards_dir = _cards_dir(root)
    on_disk = {p.name for p in cards_dir.glob("*") if p.is_file()} if cards_dir.is_dir() else set()
    for name in sorted(on_disk - {f"{i}.json" for i in entries}):
        problems.append(f"cards/{name}: not listed in index.json")
    cards: dict[str, ResearchCard] = {}
    for card_id, entry in sorted(entries.items()):
        prefix = f"cards/{card_id}.json"
        if not _ID.match(card_id):
            problems.append(f"{prefix}: invalid id")
            continue
        path = cards_dir / f"{card_id}.json"
        if not path.is_file():
            problems.append(f"{prefix}: missing")
            continue
        text = path.read_text(encoding="utf-8")
        try:
            card = load_card(path)
        except CardError as exc:
            problems.append(f"{prefix}: {exc}")
            continue
        cards[card_id] = card
        if card.id != card_id:
            problems.append(f"{prefix}: holds card {card.id}")
        problems += [f"{prefix}: {p}" for p in verify_card(card)]
        problems += [f"{prefix}: advisory wording, {i}" for i in _advice_issues(card)]
        if text != _canonical(card):
            problems.append(f"{prefix}: not in canonical form")
        if _sha(text) != entry.get("file_sha256"):
            problems.append(f"{prefix}: file_sha256 differs from the index")
        expected = _entry(card, text, entry, [r for r in repros if r.get("card_id") == card_id])
        for key in (*_ENTRY_FROM_CARD, "tags", "badges", "reproductions"):
            if entry.get(key) != expected[key]:
                problems.append(
                    f"{prefix}: index {key} is {entry.get(key)!r}, expected {expected[key]!r}"
                )
    for number, rec in enumerate(repros, 1):
        problems += _repro_problems(rec, number, cards, entries)
    return problems


def _repro_problems(
    rec: Mapping[str, Any],
    number: int,
    cards: Mapping[str, ResearchCard],
    entries: Mapping[str, Any],
) -> list[str]:
    where = f"reproductions.jsonl:{number}"
    missing = [k for k in _REPRO_KEYS if k not in rec]
    if missing:
        return [f"{where}: missing {', '.join(missing)}"]
    out: list[str] = []
    if rec["card_id"] not in entries:
        return [f"{where}: card {rec['card_id']} is not in the index"]
    for key in ("expected_result_sha256", "got_result_sha256"):
        if not isinstance(rec[key], str) or not _HASH.match(rec[key]):
            out.append(f"{where}: {key} is not a SHA-256 hex digest")
    if out:
        return out
    card = cards.get(rec["card_id"])
    if card is not None and rec["expected_result_sha256"] != card.result_sha256:
        out.append(f"{where}: expected_result_sha256 is not the card's result_sha256")
    if rec["match"] is not (rec["expected_result_sha256"] == rec["got_result_sha256"]):
        out.append(f"{where}: match disagrees with the recorded hashes")
    if not isinstance(rec["by"], str) or not _WHO.match(rec["by"]):
        out.append(f"{where}: by is not a name")
    if not isinstance(rec["at"], str) or not _WHEN.match(rec["at"]):
        out.append(f"{where}: at is not an ISO date or time")
    return out


# --------------------------------------------------------------------------- reproduction


@dataclass(frozen=True)
class ReproResult:
    """What a rerun produced: the method used and the result hash it obtained."""

    method: str
    result_sha256: str


Rerun = Callable[[ResearchCard], ResearchCard | str]


def _hash_of(value: Any) -> str:
    if isinstance(value, str) and _HASH.match(value):
        return value
    if isinstance(value, ResearchCard):
        return value.sealed().result_sha256 if not value.result_sha256 else value.result_sha256
    if isinstance(value, Mapping) and isinstance(value.get("result_sha256"), str):
        return value["result_sha256"]
    digest = getattr(value, "result_sha256", None)
    if isinstance(digest, str) and _HASH.match(digest):
        return digest
    raise NotReproducible("the rerun did not return a card or a result hash")


def reproduce_card(card: ResearchCard, *, rerun: Rerun | None = None) -> ReproResult:
    """Rerun ``card`` and return the method and the ``result_sha256`` obtained.

    With ``rerun`` (a function card -> card or hash) that function is used.  Otherwise the
    card's recorded command is rerun by ``vietquant.cli.card.reproduce_card``, which allows only
    the commands it knows how to replay; a refused or failing command raises
    :class:`NotReproducible` ("not reproducible here") and nothing is recorded.
    """
    if rerun is not None:
        return ReproResult("custom", _hash_of(rerun(card)))
    command = card.provenance.get("command")
    if not isinstance(command, str) or not command.strip():
        raise NotReproducible("not reproducible here: the card records no provenance.command")
    from vietquant.cli.card import reproduce_card as replay

    try:
        outcome = replay(card)
    except (CardError, ValueError, OSError) as exc:
        raise NotReproducible(f"not reproducible here: {exc}") from None
    if outcome["problems"] and not outcome["result_sha256"]:
        raise RegistryError(f"rerun refused: {'; '.join(map(str, outcome['problems']))}")
    return ReproResult("vietquant card reproduce", _hash_of(outcome))


def record_reproduction(
    root: Path | str, card_id: str, *, by: str, at: str, rerun: Rerun | None = None
) -> dict[str, Any]:
    """Rerun a registered card and append the outcome (match or not) to ``reproductions.jsonl``."""
    root = Path(root)
    by = _check_who(by, "by", required=True)
    at = _check_when(at, "at", required=True)
    card = load_registry_card(root, _check_id(card_id))
    result = reproduce_card(card, rerun=rerun)
    record = {
        "card_id": card_id,
        "by": by,
        "at": at,
        "method": result.method,
        "command": str(card.provenance.get("command", "")),
        "expected_result_sha256": card.result_sha256,
        "got_result_sha256": result.result_sha256,
        "match": result.result_sha256 == card.result_sha256,
    }
    with (root / "reproductions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    _refresh(root)
    return record
