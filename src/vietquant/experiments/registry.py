"""Local experiment registry: every run's config, code version, data fingerprint, metrics.

Model: one SQLite file (stdlib ``sqlite3``, WAL journal) holds a ``runs`` table.  Each
operation opens its own short-lived connection, so threads and processes can write
concurrently (SQLite serialises writers; the busy timeout absorbs contention).  A run row is
inserted as ``running`` when :func:`track` is entered and finalised as ``ok`` or ``failed``
(with the error type and message) on exit, so a crash leaves a visible trace.

Identity and reproducibility:

* ``config_hash`` is the SHA-256 of the canonical JSON of the config (sorted keys, no NaN), so
  equal numbers written differently differ: ``1`` and ``1.0``, or ``0.1`` and ``Decimal("0.1")``
  (written as the text ``"0.1"``).
* ``code_version`` is the package version plus the git commit when the package is
  ``src/vietquant`` of a git checkout (``+g<sha12>``, suffixed ``.dirty`` for uncommitted
  changes); an installed wheel reports the version alone.
* ``data_fingerprint`` is a SHA-256 over the inputs you pass (``MarketData``, ``Table``,
  files, JSON-able values); it is empty when none are given.  :func:`log_backtest` hashes the
  run's bars; :func:`log_regime` and :func:`log_rl` hash the bars and files their config reads.
* :func:`~vietquant.experiments.reproduction.reproduce` re-runs a logged backtest, RL or regime
  config and reports every metric that differs.  A match proves the code and data still produce
  the same numbers on this machine; it says nothing about other platforms.

Limits: metrics are floats (non-finite values are rejected, not stored); artifacts are
recorded by path and SHA-256, never copied.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, TypeGuard

from vietquant.tables import Table

KINDS = ("backtest", "regime", "rl", "ml", "custom")
STATUSES = ("running", "ok", "failed")
ENV_VAR = "VIETQUANT_EXPERIMENTS"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    created TEXT NOT NULL,
    config TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    code_version TEXT NOT NULL,
    data_fingerprint TEXT NOT NULL,
    params TEXT NOT NULL,
    metrics TEXT NOT NULL,
    tags TEXT NOT NULL,
    artifacts TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_s REAL,
    error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS runs_created ON runs (created);
CREATE INDEX IF NOT EXISTS runs_kind ON runs (kind);
CREATE INDEX IF NOT EXISTS runs_config_hash ON runs (config_hash);
"""

_COLUMNS = (
    "id name kind created config config_hash code_version data_fingerprint params metrics "
    "tags artifacts status duration_s error"
).split()


class ExperimentError(ValueError):
    """Invalid experiment input or an unknown / ambiguous run id."""


# --------------------------------------------------------------------------- hashing


def _json_default(value: object) -> object:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set | frozenset):
        return sorted(value, key=repr)
    raise TypeError(f"value of type {type(value).__name__} is not JSON-serialisable")


def canonical_json(value: object) -> str:
    """Deterministic JSON text (sorted keys, compact, NaN/inf rejected)."""
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), default=_json_default, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise ExperimentError(f"value is not JSON-serialisable: {exc}") from None


def config_hash(config: object) -> str:
    """SHA-256 hex digest of the canonical JSON of ``config``."""
    return hashlib.sha256(canonical_json(config).encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame(digest: Any, payload: bytes | bytearray) -> None:
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


def _table_date(value: date) -> dict[str, str]:
    return {"date": value.isoformat()}


def _number_text(value: Decimal) -> str:
    """Plain decimal text of ``value`` without trailing fractional zeros, ``0`` for zero.

    Equal numbers give equal text whatever their written form: ``1000``, ``1000.0`` and
    ``1E+3`` all give ``1000``.  Exact: the digits are never rounded or passed through float.
    """
    text = str(value)
    if "E" in text:
        text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _table_cell(value: object) -> object:
    """A float that is a whole number hashes as that integer, as a Decimal or int would."""
    if type(value) is float and value.is_integer():
        return int(value)
    return value


def _feed(digest: Any, obj: object) -> None:
    from vietquant.data.bars import MarketData

    # Each tag has a fixed grammar. Never use a sentinel to terminate arbitrary bytes.
    if isinstance(obj, MarketData):
        digest.update(b"M")
        digest.update(len(obj.symbols).to_bytes(8, "big"))
        num = _number_text
        for symbol in obj.symbols:
            _frame(digest, symbol.encode())
            rows = obj.rows(symbol)
            digest.update(len(rows).to_bytes(8, "big"))
            # Integer and finite Decimal text cannot contain commas or newlines.
            text = "".join(
                f"{b.ts_ns},{num(b.open)},{num(b.high)},{num(b.low)},{num(b.close)},"
                f"{num(b.volume)}\n"
                for b in rows
            )
            digest.update(text.encode("ascii"))
    elif isinstance(obj, Table):
        digest.update(b"T")
        columns = obj.columns
        digest.update(len(columns).to_bytes(8, "big"))
        for column in columns:
            _frame(digest, column.encode())
            # Table cells are scalars, so an ISO date tagged as an object cannot alias text.
            try:
                payload = json.dumps(
                    [_table_cell(v) for v in obj[column]],
                    separators=(",", ":"),
                    allow_nan=False,
                    default=_table_date,
                )
            except ValueError as exc:
                raise ExperimentError(f"value is not JSON-serialisable: {exc}") from None
            _frame(digest, payload.encode())
    elif isinstance(obj, Path):
        if not obj.is_file():
            raise ExperimentError(f"data fingerprint input {str(obj)!r} is not a file")
        digest.update(b"F")
        digest.update(file_sha256(obj).encode("ascii"))
    elif isinstance(obj, bytes | bytearray):
        digest.update(b"B")
        _frame(digest, obj)
    else:
        digest.update(b"J")
        _frame(digest, canonical_json(obj).encode())


def fingerprint(*inputs: object) -> str:
    """SHA-256 over data inputs: ``MarketData``, ``Table``, a ``Path`` (file bytes), bytes or any
    JSON-able value.  Order matters; no inputs gives ``""``."""
    if not inputs:
        return ""
    digest = hashlib.sha256(b"vietquant.fingerprint/2\x00")
    for obj in inputs:
        _feed(digest, obj)
    return digest.hexdigest()


_VERSION: str | None = None


def code_version() -> str:
    """Package version (``0+source`` for a source tree that was never installed) plus
    ``+g<sha12>[.dirty]`` when the package is ``src/vietquant`` of a git checkout."""
    global _VERSION
    version = _VERSION
    if version is None:
        import vietquant

        version = vietquant.__version__ + _git_suffix(Path(__file__).resolve().parent.parent)
        _VERSION = version
    return version


def _git_suffix(package: Path) -> str:
    """``+g<sha12>[.dirty]`` when the package directory ``package`` is ``src/vietquant`` of its
    git work tree, else ``""``.

    A wheel installed in a virtual environment inside another repository sits in a work tree
    too, but that commit is not the package's.
    """

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(package), *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    if not top or (Path(top) / "src" / "vietquant").resolve() != package:
        return ""
    commit = git("rev-parse", "--short=12", "HEAD")
    if not commit:
        return ""
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", str(package))
    return f"+g{commit}" + (".dirty" if dirty else "")


# --------------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class Run:
    """One logged experiment run (immutable snapshot read from the store)."""

    id: str
    name: str
    kind: str
    created: str
    config: dict[str, Any]
    config_hash: str
    code_version: str
    data_fingerprint: str
    params: dict[str, Any]
    metrics: dict[str, float]
    tags: tuple[str, ...]
    artifacts: tuple[dict[str, Any], ...]
    status: str
    duration_s: float | None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "created": self.created,
            "config": self.config,
            "config_hash": self.config_hash,
            "code_version": self.code_version,
            "data_fingerprint": self.data_fingerprint,
            "params": self.params,
            "metrics": self.metrics,
            "tags": list(self.tags),
            "artifacts": list(self.artifacts),
            "status": self.status,
            "duration_s": self.duration_s,
            "error": self.error,
        }


def _row_to_run(row: sqlite3.Row) -> Run:
    return Run(
        id=row["id"],
        name=row["name"],
        kind=row["kind"],
        created=row["created"],
        config=json.loads(row["config"]),
        config_hash=row["config_hash"],
        code_version=row["code_version"],
        data_fingerprint=row["data_fingerprint"],
        params=json.loads(row["params"]),
        metrics=json.loads(row["metrics"]),
        tags=tuple(json.loads(row["tags"])),
        artifacts=tuple(json.loads(row["artifacts"])),
        status=row["status"],
        duration_s=row["duration_s"],
        error=row["error"],
    )


_ID = re.compile(r"[0-9a-f]{1,32}")


def _check_metric(name: object, value: object) -> float:
    if not isinstance(name, str) or not name:
        raise ExperimentError("metric names must be non-empty strings")
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
        raise ExperimentError(f"metric {name!r} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ExperimentError(f"metric {name!r} must be finite")
    return number


def _check_tags(tags: Iterable[str]) -> tuple[str, ...]:
    if isinstance(tags, str):
        raise ExperimentError("tags must be an iterable of strings, not a single string")
    out = tuple(dict.fromkeys(tags))
    if not all(isinstance(t, str) and t and "," not in t for t in out):
        raise ExperimentError("tags must be non-empty strings without commas")
    return out


# --------------------------------------------------------------------------- store


def default_path() -> Path:
    """``$VIETQUANT_EXPERIMENTS`` or ``~/.vietquant/experiments.db``."""
    override = os.environ.get(ENV_VAR)
    return (
        Path(override).expanduser() if override else Path.home() / ".vietquant" / "experiments.db"
    )


class ExperimentStore:
    """SQLite-backed run store; safe to share between threads and processes.

    ``create=False`` opens an existing registry only: a missing file raises
    :class:`ExperimentError` instead of being created."""

    def __init__(self, path: str | Path | None = None, *, create: bool = True) -> None:
        self.path = Path(path).expanduser() if path is not None else default_path()
        self._create = create
        self._ready = False
        self._lock = threading.Lock()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if not self._ready:
            with self._lock:
                if not self._ready:
                    if not self._create and not self.path.is_file():
                        raise ExperimentError(
                            f"no experiment registry at {self.path}; runs are logged from "
                            "Python with log_backtest, log_rl, log_regime or track"
                        )
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    boot = sqlite3.connect(self.path, timeout=60)
                    try:
                        boot.execute("PRAGMA journal_mode=WAL")
                        boot.executescript(_SCHEMA)
                        boot.commit()
                    finally:
                        boot.close()
                    self._ready = True
        conn = sqlite3.connect(self.path, timeout=60, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=60000")
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------ writes
    def create(
        self,
        kind: str,
        config: Mapping[str, Any],
        *,
        name: str | None = None,
        tags: Iterable[str] = (),
        params: Mapping[str, Any] | None = None,
        data_fingerprint: str = "",
    ) -> str:
        """Insert a ``running`` run and return its id."""
        if kind not in KINDS:
            raise ExperimentError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
        if not isinstance(config, Mapping):
            raise ExperimentError("config must be a mapping")
        record = {
            "name": name or kind,
            "kind": kind,
            "created": datetime.now(UTC).isoformat(timespec="microseconds"),
            "config": canonical_json(config),
            "config_hash": config_hash(config),
            "code_version": code_version(),
            "data_fingerprint": data_fingerprint,
            "params": canonical_json(dict(params or {})),
            "metrics": "{}",
            "tags": json.dumps(list(_check_tags(tags))),
            "artifacts": "[]",
            "status": "running",
            "duration_s": None,
            "error": "",
        }
        with self._connect() as conn:
            for _ in range(5):
                run_id = secrets.token_hex(6)
                try:
                    conn.execute(
                        f"INSERT INTO runs (id, {', '.join(list(record))}) "
                        f"VALUES (?{', ?' * len(record)})",
                        [run_id, *record.values()],
                    )
                except sqlite3.IntegrityError:
                    continue
                return run_id
        raise ExperimentError("could not allocate a unique run id")

    def update(
        self,
        run_id: str,
        *,
        params: Mapping[str, Any] | None = None,
        metrics: Mapping[str, float] | None = None,
        tags: Iterable[str] | None = None,
        artifacts: Sequence[Mapping[str, Any]] | None = None,
        data_fingerprint: str | None = None,
        status: str | None = None,
        duration_s: float | None = None,
        error: str | None = None,
    ) -> None:
        """Merge ``params``/``metrics`` into the stored dicts and replace the other given fields."""
        if status is not None and status not in STATUSES:
            raise ExperimentError(f"status must be one of {', '.join(STATUSES)}")
        clean = {k: _check_metric(k, v) for k, v in (metrics or {}).items()}
        with self._write(run_id) as (row, sets):
            if params is not None:
                sets["params"] = canonical_json({**json.loads(row["params"]), **params})
            if metrics is not None:
                sets["metrics"] = canonical_json({**json.loads(row["metrics"]), **clean})
            if tags is not None:
                sets["tags"] = json.dumps(list(_check_tags(tags)))
            if artifacts is not None:
                sets["artifacts"] = canonical_json(list(artifacts))
            if data_fingerprint is not None:
                sets["data_fingerprint"] = data_fingerprint
            if status is not None:
                sets["status"] = status
            if duration_s is not None:
                sets["duration_s"] = float(duration_s)
            if error is not None:
                sets["error"] = error

    def _append(
        self,
        run_id: str,
        *,
        tags: Iterable[str] = (),
        artifacts: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Append to the stored tags and artifacts within one write transaction, so concurrent
        appends to the same run never drop each other's entries."""
        new_tags = _check_tags(tags)
        with self._write(run_id) as (row, sets):
            if new_tags:
                sets["tags"] = json.dumps(list(_check_tags([*json.loads(row["tags"]), *new_tags])))
            if artifacts:
                sets["artifacts"] = canonical_json([*json.loads(row["artifacts"]), *artifacts])

    @contextmanager
    def _write(self, run_id: str) -> Iterator[tuple[sqlite3.Row, dict[str, Any]]]:
        """Yield the run's stored lists and a dict of column assignments, applied on exit in the
        same ``BEGIN IMMEDIATE`` transaction as the read."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT params, metrics, tags, artifacts FROM runs WHERE id = ?", (run_id,)
                ).fetchone()
                if row is None:
                    raise ExperimentError(f"unknown run id {run_id!r}")
                sets: dict[str, Any] = {}
                yield row, sets
                if sets:
                    assignments = ", ".join(f"{k} = ?" for k in sets)
                    conn.execute(
                        f"UPDATE runs SET {assignments} WHERE id = ?", [*sets.values(), run_id]
                    )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def delete(self, run_id: str) -> None:
        """Remove a run (artifact files are left on disk)."""
        full = self.resolve(run_id)
        with self._connect() as conn:
            conn.execute("DELETE FROM runs WHERE id = ?", (full,))

    # ------------------------------------------------------------------ reads
    def resolve(self, run_id: str) -> str:
        """Expand a unique id prefix to the full id."""
        if not isinstance(run_id, str) or _ID.fullmatch(run_id) is None:
            raise ExperimentError(f"invalid run id {run_id!r}")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id FROM runs WHERE id LIKE ? ORDER BY id LIMIT 3", (run_id + "%",)
            ).fetchall()
        if not rows:
            raise ExperimentError(f"unknown run id {run_id!r}")
        if len(rows) > 1 and rows[0]["id"] != run_id:
            raise ExperimentError(f"run id prefix {run_id!r} is ambiguous")
        return run_id if rows[0]["id"] == run_id else rows[0]["id"]

    def get(self, run_id: str) -> Run:
        """One run by full id or unique prefix."""
        full = self.resolve(run_id)
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (full,)).fetchone()
        if row is None:  # deleted between resolve and read
            raise ExperimentError(f"unknown run id {run_id!r}")
        return _row_to_run(row)

    def runs(
        self,
        *,
        kind: str | None = None,
        status: str | None = None,
        config_hash: str | None = None,
        since: str | datetime | None = None,
        until: str | datetime | None = None,
    ) -> list[Run]:
        """Runs newest first, filtered in SQL by the cheap fields."""
        where, args = [], []
        if kind is not None:
            if kind not in KINDS:
                raise ExperimentError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
            where.append("kind = ?")
            args.append(kind)
        if status is not None:
            if status not in STATUSES:
                raise ExperimentError(f"status must be one of {', '.join(STATUSES)}")
            where.append("status = ?")
            args.append(status)
        if config_hash is not None:
            where.append("config_hash LIKE ?")
            args.append(config_hash + "%")
        for bound, op in ((since, ">="), (until, "<")):
            if bound is not None:
                where.append(f"created {op} ?")
                args.append(_iso(bound))
        sql = "SELECT * FROM runs"
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._connect() as conn:
            rows = conn.execute(sql + " ORDER BY created DESC, id", args).fetchall()
        return [_row_to_run(r) for r in rows]


def _iso(value: str | datetime) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ExperimentError("since/until datetimes must be timezone-aware")
        return value.astimezone(UTC).isoformat(timespec="microseconds")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ExperimentError(f"since/until must be ISO-8601 timestamps, got {value!r}") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).isoformat(timespec="microseconds")


def default_store() -> ExperimentStore:
    """A store on :func:`default_path` (re-read from the environment on every call)."""
    return ExperimentStore()


# --------------------------------------------------------------------------- tracking


class Tracker:
    """Handle yielded by :func:`track`; buffers nothing, every call writes through."""

    def __init__(self, store: ExperimentStore, run_id: str) -> None:
        self.store = store
        self.id = run_id

    def log_params(self, **params: Any) -> None:
        """Merge ``params`` (JSON-able) into the run's parameters."""
        self.store.update(self.id, params=params)

    def log_metrics(self, **metrics: float) -> None:
        """Merge finite numeric ``metrics``; non-finite or non-numeric values raise."""
        self.store.update(self.id, metrics=metrics)

    def add_tags(self, *tags: str) -> None:
        self.store._append(self.id, tags=tags)

    def set_data(self, *inputs: object) -> str:
        """Record the data fingerprint of ``inputs`` (see :func:`fingerprint`)."""
        digest = fingerprint(*inputs)
        self.store.update(self.id, data_fingerprint=digest)
        return digest

    def log_artifact(self, path: str | Path, name: str | None = None) -> dict[str, Any]:
        """Record an existing file by absolute path, size and SHA-256 (the file is not copied)."""
        target = Path(path).expanduser().resolve()
        if not target.is_file():
            raise ExperimentError(f"artifact {str(path)!r} is not a file")
        entry = {
            "name": name or target.name,
            "path": str(target),
            "sha256": file_sha256(target),
            "bytes": target.stat().st_size,
        }
        self.store._append(self.id, artifacts=[entry])
        return entry

    def run(self) -> Run:
        return self.store.get(self.id)


@contextmanager
def track(
    kind: str,
    config: Mapping[str, Any],
    *,
    name: str | None = None,
    tags: Iterable[str] = (),
    params: Mapping[str, Any] | None = None,
    data: Iterable[object] = (),
    store: ExperimentStore | None = None,
) -> Iterator[Tracker]:
    """Log one run: ``with track("ml", cfg, data=[panel]) as run: run.log_metrics(ic=0.03)``.

    The run is stored as ``running`` immediately and finalised as ``ok`` (or ``failed`` with the
    exception type and message, which is then re-raised) with its wall-clock duration.
    """
    store = store or default_store()
    inputs = tuple(data)
    run_id = store.create(
        kind,
        config,
        name=name,
        tags=tags,
        params=params,
        data_fingerprint=fingerprint(*inputs),
    )
    tracker = Tracker(store, run_id)
    started = time.perf_counter()
    try:
        yield tracker
    except BaseException as exc:
        store.update(
            run_id,
            status="failed",
            duration_s=time.perf_counter() - started,
            error=f"{type(exc).__name__}: {exc}"[:2000],
        )
        raise
    store.update(run_id, status="ok", duration_s=time.perf_counter() - started)


# --------------------------------------------------------------------------- extractors


def _numeric(value: object) -> TypeGuard[float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _flatten(
    node: object,
    prefix: str,
    out: dict[str, float],
    depth: int,
    *,
    skip: frozenset[str] = frozenset(),
) -> None:
    """Collect finite numeric leaves (booleans excluded) of nested dicts as dotted names."""
    if _numeric(node):
        out[prefix] = float(node)
    elif isinstance(node, Mapping) and depth > 0:
        for key, value in node.items():
            if str(key) in skip:
                continue
            _flatten(value, f"{prefix}.{key}" if prefix else str(key), out, depth - 1, skip=skip)


def backtest_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """Key metrics of a :class:`~vietquant.lab.BacktestRun` summary.

    ``performance`` keys keep their names (``sharpe``, ``max_drawdown``...), ``trading`` keys get a
    ``trade_`` prefix, plus ``probabilistic_sharpe``, ``fills`` and ``orders``.  ``None`` and
    non-finite values are skipped.
    """
    out: dict[str, float] = {}
    for key, value in (summary.get("performance") or {}).items():
        if _numeric(value):
            out[key] = float(value)
    for key, value in (summary.get("trading") or {}).items():
        if _numeric(value):
            out[f"trade_{key}"] = float(value)
    psr = (summary.get("significance") or {}).get("probabilistic_sharpe")
    if _numeric(psr):
        out["probabilistic_sharpe"] = float(psr)
    for key in ("fills", "orders"):
        if _numeric(summary.get(key)):
            out[key] = float(summary[key])
    return out


def rl_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """Key metrics of an :class:`~vietquant.rl.experiment.RLExperiment` summary: the training
    reward trend and every numeric statistic of each evaluated policy (``test.policies...``)."""
    out: dict[str, float] = {}
    train = summary.get("train") or {}
    for key in ("episodes", "mean_reward_first_window", "mean_reward_last_window"):
        if _numeric(train.get(key)):
            out[f"train.{key}"] = float(train[key])
    if _numeric(train.get("final_validation_return")):
        out["train.final_validation_return"] = float(train["final_validation_return"])
    test = summary.get("test") or {}
    _flatten(test.get("policies") or {}, "test.policies", out, 3)
    _flatten(test.get("agent_vs_baselines") or {}, "test.agent_vs_baselines", out, 3)
    if isinstance(test.get("agent_beats_all"), bool):
        out["test.agent_beats_all"] = float(test["agent_beats_all"])
    return out


def regime_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    """Key metrics of a :class:`~vietquant.regimes.study.RegimeStudy` summary: regime shares and
    switching, HMM fit, autocorrelation tests, signal/validation statistics and trade counts."""
    out: dict[str, float] = {}
    if _numeric(summary.get("bars")):
        out["bars"] = float(summary["bars"])
    for section in ("acf", "regimes", "hmm", "trades", "snooping", "validation"):
        _flatten(summary.get(section) or {}, section, out, 4, skip=frozenset({"rows"}))
    return out


# --------------------------------------------------------------------------- log helpers


def _log(
    kind: str,
    config: Mapping[str, Any],
    metrics: Mapping[str, float],
    *,
    name: str,
    tags: Iterable[str],
    params: Mapping[str, Any],
    data_fingerprint: str,
    artifacts: Iterable[str | Path],
    store: ExperimentStore | None,
    duration_s: float | None,
) -> Run:
    """Insert a finished run; ``duration_s`` is the caller-measured run time (NULL if unknown)."""
    store = store or default_store()
    run_id = store.create(
        kind, config, name=name, tags=tags, params=params, data_fingerprint=data_fingerprint
    )
    tracker = Tracker(store, run_id)
    try:
        tracker.log_metrics(**metrics)
        for path in artifacts:
            tracker.log_artifact(path)
    except BaseException as exc:
        store.update(run_id, status="failed", error=f"{type(exc).__name__}: {exc}"[:2000])
        raise
    store.update(run_id, status="ok", duration_s=duration_s)
    return tracker.run()


def log_backtest(
    run: Any,
    config: Mapping[str, Any],
    *,
    name: str | None = None,
    tags: Iterable[str] = (),
    base_dir: str | Path | None = None,
    artifacts: Iterable[str | Path] = (),
    duration_s: float | None = None,
    store: ExperimentStore | None = None,
) -> Run:
    """Log a finished :class:`~vietquant.lab.BacktestRun` with the lab ``config`` that made it.

    The data fingerprint hashes the run's actual bars.  Pass ``base_dir`` when the config reads
    relative files, so :func:`~vietquant.experiments.reproduction.reproduce` can find them again.
    """
    strategy = run.summary["strategy"]
    params: dict[str, Any] = {"strategy": strategy["name"]}
    params.update({f"strategy.{k}": v for k, v in dict(strategy["params"]).items()})
    if base_dir is not None:
        params["base_dir"] = str(Path(base_dir).resolve())
    return _log(
        "backtest",
        config,
        backtest_metrics(run.summary),
        name=name or str(config.get("title") or strategy["name"]),
        tags=tags,
        params=params,
        data_fingerprint=fingerprint(run.data),
        artifacts=artifacts,
        store=store,
        duration_s=duration_s,
    )


def log_rl(
    experiment: Any,
    config: Mapping[str, Any],
    *,
    name: str | None = None,
    tags: Iterable[str] = (),
    base_dir: str | Path | None = None,
    artifacts: Iterable[str | Path] = (),
    duration_s: float | None = None,
    store: ExperimentStore | None = None,
) -> Run:
    """Log a finished :class:`~vietquant.rl.experiment.RLExperiment` with its config.

    The data fingerprint is the experiment's ``data_fingerprint``: the ``env`` config and the
    bars and files its environments read during the run.  Pass ``base_dir`` when the config
    reads relative files, so :func:`~vietquant.experiments.reproduction.reproduce` can find them
    again."""
    summary = experiment.summary
    params: dict[str, Any] = {
        "env": summary["env"]["id"],
        "agent": summary["agent"]["name"],
        "seed": summary["seed"],
    }
    params.update({f"agent.{k}": v for k, v in summary["agent"]["params"].items()})
    if base_dir is not None:
        params["base_dir"] = str(Path(base_dir).resolve())
    return _log(
        "rl",
        config,
        rl_metrics(summary),
        name=name or str(summary.get("title") or params["agent"]),
        tags=tags,
        params=params,
        data_fingerprint=experiment.data_fingerprint,
        artifacts=artifacts,
        store=store,
        duration_s=duration_s,
    )


def log_regime(
    study: Any,
    config: Mapping[str, Any],
    *,
    name: str | None = None,
    tags: Iterable[str] = (),
    base_dir: str | Path | None = None,
    artifacts: Iterable[str | Path] = (),
    duration_s: float | None = None,
    store: ExperimentStore | None = None,
) -> Run:
    """Log a finished :class:`~vietquant.regimes.study.RegimeStudy` with its config.

    The data fingerprint hashes the bars the study ran on (``study.data``).  Pass ``base_dir``
    when the config reads relative files, so
    :func:`~vietquant.experiments.reproduction.reproduce` can find them again."""
    summary = study.summary
    params: dict[str, Any] = {"symbol": summary.get("symbol"), "seed": summary.get("seed")}
    params.update({f"spec.{k}": v for k, v in (summary.get("spec") or {}).items()})
    if base_dir is not None:
        params["base_dir"] = str(Path(base_dir).resolve())
    return _log(
        "regime",
        config,
        regime_metrics(summary),
        name=name or str(summary.get("title") or "regime study"),
        tags=tags,
        params=params,
        data_fingerprint=fingerprint(study.data),
        artifacts=artifacts,
        store=store,
        duration_s=duration_s,
    )


# --------------------------------------------------------------------------- query


_FILTER = re.compile(
    r"\s*([A-Za-z_][\w.]*)\s*(>=|<=|==|!=|>|<)\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*"
)
_OPS: dict[str, Callable[[float, float], bool]] = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def search(
    filters: Mapping[str, Any] | None = None,
    *,
    store: ExperimentStore | None = None,
    limit: int | None = None,
) -> list[Run]:
    """Runs (newest first) matching every filter.

    Keys: ``kind``, ``status``, ``config_hash`` (prefix), ``since``/``until`` (ISO time),
    ``name`` (case-insensitive substring), ``tag`` (str or list: all must be present),
    ``code_version`` (prefix), ``data_fingerprint`` (prefix), ``params`` (mapping: exact
    equality) and ``metrics`` (list of ``"sharpe>1"`` style expressions; runs lacking the metric
    do not match).  Unknown keys raise.
    """
    spec = dict(filters or {})
    store = store or default_store()
    sql = {k: spec.pop(k, None) for k in ("kind", "status", "config_hash", "since", "until")}
    name, tag = spec.pop("name", None), spec.pop("tag", None)
    version, fp = spec.pop("code_version", None), spec.pop("data_fingerprint", None)
    params, metric_exprs = spec.pop("params", None), spec.pop("metrics", None)
    if spec:
        raise ExperimentError(f"unknown search filter(s): {', '.join(sorted(spec))}")
    tags = [tag] if isinstance(tag, str) else list(tag or [])
    conditions = []
    for expr in [metric_exprs] if isinstance(metric_exprs, str) else list(metric_exprs or []):
        match = _FILTER.fullmatch(expr)
        if match is None:
            raise ExperimentError(f"metric filter {expr!r} must look like 'sharpe>1'")
        conditions.append((match[1], _OPS[match[2]], float(match[3])))

    out = []
    for run in store.runs(**sql):
        if name is not None and name.lower() not in run.name.lower():
            continue
        if not set(tags) <= set(run.tags):
            continue
        if version is not None and not run.code_version.startswith(version):
            continue
        if fp is not None and not run.data_fingerprint.startswith(fp):
            continue
        if params is not None and any(run.params.get(k) != v for k, v in params.items()):
            continue
        if any(m not in run.metrics or not op(run.metrics[m], v) for m, op, v in conditions):
            continue
        out.append(run)
        if limit is not None and len(out) >= limit:
            break
    return out


def compare(run_ids: Sequence[str], *, store: ExperimentStore | None = None) -> Table:
    """Side-by-side table: one row per field, one column per run id.

    Rows: ``name``, ``kind``, ``status``, ``code_version``, ``config_hash``, ``data_fingerprint``
    (shortened), then ``param.<k>`` and ``metric.<k>`` for the union of keys (``None`` where a run
    lacks it).  With exactly two runs a ``delta`` column (second minus first) is added for
    numeric metrics and params.
    """
    if len(run_ids) < 1:
        raise ExperimentError("compare needs at least one run id")
    store = store or default_store()
    runs = [store.get(r) for r in run_ids]
    if len({r.id for r in runs}) != len(runs):
        raise ExperimentError("compare needs distinct run ids")
    keys: list[str] = []
    values: list[list[object]] = []

    def add(key: str, getter: Callable[[Run], object]) -> None:
        keys.append(key)
        values.append([getter(r) for r in runs])

    add("name", lambda r: r.name)
    add("kind", lambda r: r.kind)
    add("status", lambda r: r.status)
    add("code_version", lambda r: r.code_version)
    add("config_hash", lambda r: r.config_hash[:12])
    add("data_fingerprint", lambda r: r.data_fingerprint[:12])
    for p in sorted({k for r in runs for k in r.params}):
        add(f"param.{p}", lambda r, p=p: _scalar(r.params.get(p)))
    for m in sorted({k for r in runs for k in r.metrics}):
        add(f"metric.{m}", lambda r, m=m: r.metrics.get(m))
    columns: dict[str, list[object]] = {"field": list(keys)}
    for j, run in enumerate(runs):
        columns[run.id] = [row[j] for row in values]
    if len(runs) == 2:
        columns["delta"] = [
            row[1] - row[0] if _numeric(row[0]) and _numeric(row[1]) else None for row in values
        ]
    return Table(columns, name="compare")


def _scalar(value: object) -> object:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return canonical_json(value)
