"""Append-only, hash-chained signal log with detached signatures of its head.

The log is a JSONL file.  Each line is one entry in canonical JSON (sorted keys, compact) with
``seq``, ``type`` (``init``, ``signal`` or ``close``), ``at`` (ISO 8601 with a UTC offset),
``prev_sha256`` (the previous entry's ``sha256``; 64 zeros for the first) and its own ``sha256``
(SHA-256 of the canonical JSON of the entry without that field).  Entries are never edited: a
signal is ended by a later ``close`` entry.  :func:`verify_feed` re-computes the chain and checks
the rules below.

* A ``signal`` carries ``signal_id``, ``instrument``, ``exposure`` (target exposure in [-1, 1],
  negative short, 0 flat), ``horizon_days`` (>= 1), ``rationale`` (compliance-checked text) and
  the id, hash and verdict of the verified Research Card that gives the reasoning.
* A ``close`` carries ``signal_id`` and ``price``; it must refer to an open signal and happen
  strictly after it.  Timestamps never decrease along the log.

Honest limits: a valid chain proves no entry was changed, removed from the middle or reordered
since the head was recorded.  It does not prove *when* entries were written (the publisher could
rebuild the whole file) unless the head hash was shared outside the log (a post, an email, a
detached signature), and it cannot prove every signal ever made was published.  Signals are
statistical exposures, not advice.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vietquant.card.model import ResearchCard, verify_card
from vietquant.studio.textcheck import DISCLAIMER, compliance_issues

try:  # POSIX advisory lock so two publishers cannot interleave
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "GENESIS",
    "SCHEMA",
    "FeedError",
    "Verification",
    "canonical",
    "close_signal",
    "feed_state",
    "init_feed",
    "publish_signal",
    "read_entries",
    "sign_head",
    "verify_feed",
    "verify_signature",
]

SCHEMA = "vietquant.feed/1"
GENESIS = "0" * 64
NAMESPACE = "vietquant-feed"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_INSTRUMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/=^-]{0,31}$")
_HEX = re.compile(r"^[0-9a-f]{64}$")
_TYPES = ("init", "signal", "close")
_FIELDS = {
    "init": {"schema", "name", "lang", "description", "disclaimer"},
    "signal": {
        "signal_id",
        "instrument",
        "exposure",
        "horizon_days",
        "rationale",
        "card_id",
        "card_sha256",
        "card_verdict",
    },
    "close": {"signal_id", "price"},
}
_COMMON = {"seq", "type", "at", "prev_sha256", "sha256"}
Clock = Callable[[], datetime]


class FeedError(ValueError):
    """The feed log or an input to it is invalid; the message names the field or the line."""


def canonical(obj: Any) -> str:
    """Canonical JSON used for hashing and for every line of the log."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _hash(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "sha256"}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def _moment(value: str | datetime | None, clock: Clock | None, where: str) -> tuple[str, datetime]:
    if value is None:
        value = (clock or (lambda: datetime.now(UTC)))()
    if isinstance(value, str):
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            raise FeedError(
                f"{where}: {value!r} is not an ISO 8601 time such as 2026-12-03T09:30:00+07:00"
            ) from None
    else:
        moment = value
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise FeedError(f"{where}: the time needs a UTC offset (for example +07:00 or Z)")
    moment = moment.replace(microsecond=0)
    return moment.isoformat(), moment


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise FeedError(f"{where}: expected a finite number, got {value!r}")
    return float(value)


def _check_text(text: Any, where: str, *, limit: int, allow_empty: bool = False) -> str:
    if not isinstance(text, str) or (not text.strip() and not allow_empty):
        raise FeedError(f"{where}: expected non-empty text")
    if len(text) > limit:
        raise FeedError(f"{where}: at most {limit} characters")
    issues = compliance_issues(text, "vi") + compliance_issues(text, "en")
    if issues:
        raise FeedError(f"{where}: advisory or promise wording refused ({'; '.join(issues)})")
    return text


# ---------------------------------------------------------------------- verification


@dataclass(frozen=True)
class Verification:
    ok: bool
    problems: tuple[str, ...]
    entries: int
    head: str
    signals: int = 0
    open_signals: tuple[str, ...] = ()
    closed: int = 0
    notes: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "problems": list(self.problems),
            "entries": self.entries,
            "head": self.head,
            "signals": self.signals,
            "open": list(self.open_signals),
            "closed": self.closed,
            "notes": list(self.notes),
        }


def _parse_lines(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    problems: list[str] = []
    if text and not text.endswith("\n"):
        problems.append("log does not end with a newline (truncated write?)")
    for n, line in enumerate(text.split("\n")[: -1 if text.endswith("\n") else None], 1):
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, RecursionError):
            problems.append(f"line {n}: not valid JSON")
            continue
        if not isinstance(obj, dict):
            problems.append(f"line {n}: not a JSON object")
            continue
        try:
            canonical_form = canonical(obj)
        except ValueError:  # NaN or Infinity: json.loads reads them, canonical JSON has none
            problems.append(f"line {n}: contains NaN or Infinity, which is not valid JSON")
            continue
        if canonical_form != line:
            problems.append(f"line {n}: not in canonical form (edited or re-serialized)")
        obj["_line"] = n
        entries.append(obj)
    return entries, problems


def _check_chain(entries: list[dict[str, Any]], problems: list[str]) -> dict[str, Any]:
    prev_hash = GENESIS
    prev_at: datetime | None = None
    open_: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    closed = 0
    signals = 0
    for i, e in enumerate(entries):
        n = e["_line"]
        body = {k: v for k, v in e.items() if k != "_line"}
        kind = body.get("type")
        if kind not in _TYPES:
            problems.append(f"line {n}: unknown type {kind!r}")
            continue
        missing = (_COMMON | _FIELDS[kind]) - set(body)
        extra = set(body) - (_COMMON | _FIELDS[kind])
        if missing or extra:
            problems.append(
                f"line {n}: fields differ from a {kind} entry"
                + (f" (missing {sorted(missing)})" if missing else "")
                + (f" (unexpected {sorted(extra)})" if extra else "")
            )
            continue
        if body["seq"] != i:
            problems.append(f"line {n}: seq is {body['seq']!r}, expected {i}")
        if body["prev_sha256"] != prev_hash:
            problems.append(
                f"line {n}: prev_sha256 does not match the previous entry (chain broken)"
            )
        if not isinstance(body["sha256"], str) or _hash(body) != body["sha256"]:
            problems.append(f"line {n}: sha256 does not match the entry content (entry edited)")
        prev_hash = body["sha256"] if isinstance(body["sha256"], str) else prev_hash
        if (kind == "init") != (i == 0):
            rule = "only the first entry may be init" if i else "first entry must be init"
            problems.append(f"line {n}: {rule}")
        try:
            at = datetime.fromisoformat(body["at"])
            if at.utcoffset() is None:
                raise ValueError
        except (TypeError, ValueError):
            problems.append(f"line {n}: at {body['at']!r} is not an ISO time with a UTC offset")
            continue
        if prev_at is not None and at < prev_at:
            problems.append(f"line {n}: time goes backwards")
        prev_at = at
        if kind == "signal":
            _check_signal(body, n, problems, seen, open_, at)
            signals += 1
        elif kind == "close":
            sid = body["signal_id"]
            opened = open_.pop(sid, None)
            if opened is None:
                problems.append(f"line {n}: close refers to {sid!r}, which is not an open signal")
            elif at <= opened["_at"]:
                problems.append(f"line {n}: close of {sid!r} is not after its signal")
            price = body["price"]
            if isinstance(price, bool) or not isinstance(price, int | float) or not price > 0:
                problems.append(f"line {n}: close price must be a positive number")
            closed += 1
    return {"head": prev_hash, "open": tuple(open_), "signals": signals, "closed": closed}


def _check_signal(
    body: dict[str, Any],
    n: int,
    problems: list[str],
    seen: set[str],
    open_: dict[str, dict[str, Any]],
    at: datetime,
) -> None:
    sid = body["signal_id"]
    if not isinstance(sid, str) or not _ID.match(sid):
        problems.append(f"line {n}: signal_id {sid!r} is not a short identifier")
    elif sid in seen:
        problems.append(f"line {n}: duplicate signal_id {sid!r}")
    else:
        seen.add(sid)
        open_[sid] = {"_at": at}
    if not isinstance(body["instrument"], str) or not _INSTRUMENT.match(body["instrument"]):
        problems.append(f"line {n}: instrument {body['instrument']!r} is not a plain symbol")
    exposure = body["exposure"]
    if (
        isinstance(exposure, bool)
        or not isinstance(exposure, int | float)
        or not -1 <= exposure <= 1
    ):
        problems.append(f"line {n}: exposure must be a number in [-1, 1]")
    horizon = body["horizon_days"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        problems.append(f"line {n}: horizon_days must be an integer >= 1")
    if not isinstance(body["rationale"], str) or not body["rationale"].strip():
        problems.append(f"line {n}: rationale is empty")
    else:
        issues = compliance_issues(body["rationale"], "vi") + compliance_issues(
            body["rationale"], "en"
        )
        if issues:
            problems.append(f"line {n}: rationale has advisory wording ({'; '.join(issues)})")
    if not isinstance(body["card_sha256"], str) or not _HEX.match(body["card_sha256"]):
        problems.append(f"line {n}: card_sha256 is not a SHA-256 hex digest")


def _verify_text(
    text: str, expect_head: str | None = None
) -> tuple[Verification, list[dict[str, Any]]]:
    entries, problems = _parse_lines(text)
    if not entries and not problems:
        problems.append("log is empty (no init entry)")
    state = _check_chain(entries, problems)
    notes: list[str] = []
    if expect_head is not None:
        hashes = {e.get("sha256") for e in entries}
        if expect_head not in hashes:
            problems.append(f"expected head {expect_head[:16]}… is not in the chain")
        elif state["head"] == expect_head:
            notes.append("head equals the expected head")
        else:
            notes.append("the log grew after the expected head; the chain still contains it")
    result = Verification(
        ok=not problems,
        problems=tuple(problems),
        entries=len(entries),
        head=state["head"],
        signals=state["signals"],
        open_signals=state["open"],
        closed=state["closed"],
        notes=tuple(notes),
    )
    return result, entries


def read_entries(path: Path | str) -> list[dict[str, Any]]:
    """Entries of the log without verification (use :func:`verify_feed` first)."""
    entries, _ = _parse_lines(_read(path))
    return [{k: v for k, v in e.items() if k != "_line"} for e in entries]


def _read(path: Path | str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise FeedError(f"{path}: cannot read the feed log ({exc.strerror})") from None


def verify_feed(path: Path | str, *, expect_head: str | None = None) -> Verification:
    """Check the chain, the entry fields and the open/close rules of the log at ``path``.

    ``expect_head`` is a head hash published elsewhere: it must appear in the chain.
    """
    if expect_head is not None and not _HEX.match(expect_head):
        raise FeedError("expect_head: a 64-character lowercase SHA-256 hex digest")
    return _verify_text(_read(path), expect_head)[0]


def feed_state(path: Path | str) -> dict[str, Any]:
    """Verified summary: ``verification``, ``init`` entry, ``signals`` (id -> entry + close)."""
    result, entries = _verify_text(_read(path))
    if not result.ok:
        raise FeedError(f"{path} fails verification: {result.problems[0]}")
    clean = [{k: v for k, v in e.items() if k != "_line"} for e in entries]
    signals = {e["signal_id"]: {**e, "close": None} for e in clean if e["type"] == "signal"}
    for e in clean:
        if e["type"] == "close":
            signals[e["signal_id"]]["close"] = e
    return {"verification": result, "init": clean[0], "signals": signals, "entries": clean}


# ---------------------------------------------------------------------- writing


def _entry(
    prev: dict[str, Any] | None, seq: int, kind: str, at: str, fields: dict[str, Any]
) -> dict[str, Any]:
    entry = {
        "seq": seq,
        "type": kind,
        "at": at,
        "prev_sha256": prev["sha256"] if prev else GENESIS,
        **fields,
    }
    entry["sha256"] = _hash(entry)
    return entry


def init_feed(
    path: Path | str,
    *,
    name: str,
    lang: str = "en",
    description: str = "",
    at: str | datetime | None = None,
    clock: Clock | None = None,
) -> dict[str, Any]:
    """Create the log with its ``init`` entry; refuses to overwrite an existing file."""
    path = Path(path)
    if path.exists():
        raise FeedError(f"{path} exists; a feed log is never overwritten")
    if not isinstance(name, str) or not _ID.match(name):
        raise FeedError("name: letters, digits, '.', '_' or '-' (at most 64 characters)")
    if lang not in DISCLAIMER:
        raise FeedError("lang: vi or en")
    _check_text(description, "description", limit=500, allow_empty=True)
    stamp, _ = _moment(at, clock, "at")
    entry = _entry(
        None,
        0,
        "init",
        stamp,
        {
            "schema": SCHEMA,
            "name": name,
            "lang": lang,
            "description": description,
            "disclaimer": DISCLAIMER[lang],
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(canonical(entry) + "\n")
    return entry


def _append(
    path: Path | str, build: Callable[[list[dict[str, Any]], Verification], dict[str, Any]]
) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FeedError(f"{path}: no feed log; run `vietquant feed init` first")
    with path.open("a+", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        result, entries = _verify_text(handle.read())
        if not result.ok:
            raise FeedError(f"refusing to append: {path} fails verification ({result.problems[0]})")
        clean = [{k: v for k, v in e.items() if k != "_line"} for e in entries]
        entry = build(clean, result)
        handle.seek(0, 2)
        handle.write(canonical(entry) + "\n")
    return entry


def publish_signal(
    path: Path | str,
    *,
    signal_id: str,
    instrument: str,
    exposure: float,
    horizon_days: int,
    rationale: str,
    card: ResearchCard,
    at: str | datetime | None = None,
    clock: Clock | None = None,
) -> dict[str, Any]:
    """Append a signal.  ``card`` must pass :func:`verify_card` and not be ``refused``."""
    if not isinstance(signal_id, str) or not _ID.match(signal_id):
        raise FeedError("signal_id: letters, digits, '.', '_' or '-' (at most 64 characters)")
    if not isinstance(instrument, str) or not _INSTRUMENT.match(instrument):
        raise FeedError(
            "instrument: a plain symbol such as VNM, HOSE:FPT or BTC-USD (max 32 chars)"
        )
    exposure = _finite(exposure, "exposure")
    if not -1 <= exposure <= 1:
        raise FeedError("exposure: a target exposure from -1 (full short) to 1 (full long)")
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1:
        raise FeedError("horizon_days: an integer >= 1")
    _check_text(rationale, "rationale", limit=500)
    problems = verify_card(card)
    if problems or not card.card_sha256:
        raise FeedError(f"card: fails its hash check ({problems[0] if problems else 'unsealed'})")
    if card.verdict == "refused":
        raise FeedError("card: a refused card cannot be the rationale of a signal")
    stamp, moment = _moment(at, clock, "at")

    def build(entries: list[dict[str, Any]], _: Verification) -> dict[str, Any]:
        if any(e["type"] == "signal" and e["signal_id"] == signal_id for e in entries):
            raise FeedError(f"signal_id: {signal_id!r} already exists")
        last = datetime.fromisoformat(entries[-1]["at"])
        if moment < last:
            raise FeedError(f"at: {stamp} is before the last entry ({entries[-1]['at']})")
        return _entry(
            entries[-1],
            len(entries),
            "signal",
            stamp,
            {
                "signal_id": signal_id,
                "instrument": instrument,
                "exposure": exposure,
                "horizon_days": horizon_days,
                "rationale": rationale,
                "card_id": card.id,
                "card_sha256": card.card_sha256,
                "card_verdict": card.verdict,
            },
        )

    return _append(path, build)


def close_signal(
    path: Path | str,
    *,
    signal_id: str,
    price: float,
    at: str | datetime | None = None,
    clock: Clock | None = None,
) -> dict[str, Any]:
    """Append the close of an open signal at ``price`` (strictly after the signal's time)."""
    price = _finite(price, "price")
    if price <= 0:
        raise FeedError("price: must be positive")
    stamp, moment = _moment(at, clock, "at")

    def build(entries: list[dict[str, Any]], result: Verification) -> dict[str, Any]:
        if signal_id not in result.open_signals:
            known = any(e["type"] == "signal" and e["signal_id"] == signal_id for e in entries)
            raise FeedError(
                f"signal_id: {signal_id!r} is already closed"
                if known
                else f"signal_id: {signal_id!r} is not in the feed"
            )
        opened = next(e for e in entries if e["type"] == "signal" and e["signal_id"] == signal_id)
        if moment <= datetime.fromisoformat(opened["at"]):
            raise FeedError(f"at: {stamp} is not after the signal ({opened['at']})")
        if moment < datetime.fromisoformat(entries[-1]["at"]):
            raise FeedError(f"at: {stamp} is before the last entry ({entries[-1]['at']})")
        return _entry(
            entries[-1], len(entries), "close", stamp, {"signal_id": signal_id, "price": price}
        )

    return _append(path, build)


# ---------------------------------------------------------------------- signature of the head


def _head_message(head: str, seq: int) -> bytes:
    return f"{NAMESPACE}/1\nhead {head}\nseq {seq}\n".encode()


def _ssh_keygen() -> str:
    exe = shutil.which("ssh-keygen")
    if exe is None:
        raise FeedError("ssh-keygen was not found; install OpenSSH to sign or verify the head")
    return exe


def _sig_path(path: Path | str) -> Path:
    return Path(f"{path}.head.json")


def sign_head(path: Path | str, key: Path | str) -> Path:
    """Sign the verified chain head with ``ssh-keygen -Y sign`` (passphrase-less key or agent).

    Writes ``<log>.head.json`` with the head, its sequence number and the armored signature.
    """
    result = verify_feed(path)
    if not result.ok:
        raise FeedError(f"refusing to sign: {path} fails verification ({result.problems[0]})")
    exe = _ssh_keygen()
    seq = result.entries - 1
    with tempfile.TemporaryDirectory() as tmp:
        msg = Path(tmp) / "head.txt"
        msg.write_bytes(_head_message(result.head, seq))
        proc = subprocess.run(
            [exe, "-Y", "sign", "-f", str(key), "-n", NAMESPACE, str(msg)],
            capture_output=True,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
        )
        sig = Path(f"{msg}.sig")
        if proc.returncode != 0 or not sig.exists():
            raise FeedError(f"ssh-keygen could not sign: {proc.stderr.strip() or 'unknown error'}")
        armored = sig.read_text(encoding="utf-8")
    record = {
        "schema": f"{SCHEMA}.head",
        "namespace": NAMESPACE,
        "head_sha256": result.head,
        "seq": seq,
        "signature": armored,
    }
    out = _sig_path(path)
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def verify_signature(
    path: Path | str, allowed_signers: Path | str, principal: str
) -> tuple[str, str]:
    """Check ``<log>.head.json`` with ``ssh-keygen -Y verify``: ``(status, detail)``.

    ``status`` is ``valid``, ``invalid`` or ``skipped`` (no signature file, or ssh-keygen not
    installed: nothing was checked, so a caller that asked for a signature must not accept it).
    The chain is verified first, from the same read of the log: a signature over a head the
    recorded entries no longer hash to would otherwise pass.  The signed head must be an entry
    of the chain at the recorded sequence number.
    """
    sig_file = _sig_path(path)
    if not sig_file.exists():
        return "skipped", "no signature file"
    if shutil.which("ssh-keygen") is None:
        return "skipped", "ssh-keygen not installed; signature not checked"
    try:
        record = json.loads(sig_file.read_text(encoding="utf-8"))
        head, seq, armored = record["head_sha256"], record["seq"], record["signature"]
        if (
            record.get("namespace") != NAMESPACE
            or not isinstance(seq, int)
            or isinstance(seq, bool)
            or not isinstance(head, str)
            or not isinstance(armored, str)
        ):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        return "invalid", "signature file is malformed"
    verification, parsed = _verify_text(_read(path))
    if not verification.ok:
        return "invalid", f"the log fails verification ({verification.problems[0]})"
    entries = [{k: v for k, v in e.items() if k != "_line"} for e in parsed]
    if not (0 <= seq < len(entries)) or entries[seq].get("sha256") != head:
        return "invalid", "signed head is not in the chain at its recorded position"
    with tempfile.TemporaryDirectory() as tmp:
        sig = Path(tmp) / "head.sig"
        sig.write_text(armored, encoding="utf-8")
        proc = subprocess.run(
            [
                _ssh_keygen(),
                "-Y",
                "verify",
                "-f",
                str(allowed_signers),
                "-I",
                principal,
                "-n",
                NAMESPACE,
                "-s",
                str(sig),
            ],  # fmt: skip
            input=_head_message(head, seq),
            capture_output=True,
            timeout=60,
        )
    if proc.returncode == 0:
        return "valid", f"head {head[:16]}… signed by {principal}"
    return "invalid", (proc.stderr or proc.stdout).decode("utf-8", "replace").strip()
