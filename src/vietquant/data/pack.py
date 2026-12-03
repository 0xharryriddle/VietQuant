"""Data packs: a reproducible, shareable *description* of a dataset, identified by content hash.

A pack is one ``pack.json`` that says which files make a dataset (path, SHA-256, rows, columns,
period, symbols), under which licence each file was obtained and whether that licence lets it be
redistributed, how the values are dated, and how the pack was created.  The data itself is not
inside the pack.  Two researchers who hold the same files (from the same vendor, or from an
exported pack) can check that with :func:`verify_pack`, and a research card records the pack hash
(``provenance.pack``) so a reader knows exactly which data the number came from without VietQuant
ever redistributing licensed data.

``pack_sha256`` is the SHA-256 of the canonical JSON of the manifest *minus volatile fields*:
``created_from`` (commands and local paths of the machine that built it) and the hash field
itself are excluded; the schema, name, description, per-file records and point-in-time notes are
covered.  Building the same files with the same options therefore gives byte-identical manifests
and the same hash on any machine; nothing in the manifest depends on the wall clock.

File roles, detected from the columns:

* ``bars``: ``symbol``, ``ts`` or ``timestamp``, ``open``, ``high``, ``low``, ``close``
  [, ``volume``] in CSV or Parquet (the :func:`vietquant.data.io.read_bars` layout);
* ``panel`` and ``indices``: ``panel.csv`` and ``indices.csv`` of a studio panel directory
  (:meth:`vietquant.studio.panel.MarketDataset.save`); ``manifest.json`` of that directory is not
  part of the pack because it holds a fetch time;
* ``lake``: one Parquet file of a :mod:`vietquant.lake` Hive partition;
* ``table``: any other CSV or Parquet file with a header (described and hashed, not loadable as
  bars).

:func:`load_pack` verifies every file hash and returns :class:`~vietquant.data.bars.MarketData`.
Studio panel rows have a trading *date* and no time: each becomes a bar closing at 15:00 Vietnam
time (08:00 UTC) that day, and the index series join as symbols named after the index.  Lake
packs describe and verify but are read through :class:`vietquant.lake.Lake`, not ``load_pack``.

Licence handling: every file carries ``licence`` text and ``redistribution`` (``allowed``,
``not allowed`` or ``check terms``, the vocabulary of :mod:`vietquant.data.catalog`).  The default
is ``check terms``; only ``allowed`` files are copied by :func:`export_pack`.  The values are what
the builder asserted: VietQuant cannot verify a licence.

Parquet needs the ``vietquant[data]`` extra; CSV is standard library only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import posixpath
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Any

from vietquant.data.bars import MarketData
from vietquant.data.catalog import REDISTRIBUTION, CatalogError, build_catalog, find_entries

__all__ = [
    "SCHEMA",
    "FileCheck",
    "Pack",
    "PackError",
    "PackFile",
    "PackReport",
    "build_pack",
    "export_pack",
    "load_pack",
    "pack_provenance",
    "pack_sha256",
    "read_pack",
    "render_pack",
    "verify_pack",
    "write_pack",
]

SCHEMA = "vietquant.pack/1"
ROLES = ("bars", "panel", "indices", "lake", "table")
PANEL_CLOSE_UTC = time(8, 0)  # 15:00 Vietnam time
_TIME_COLUMNS = ("ts", "timestamp", "date", "time", "datetime")
_SYMBOL_COLUMNS = ("symbol", "ticker", "index")
_BAR_PRICES = ("open", "high", "low", "close")
_SUFFIXES = {".csv": "csv", ".parquet": "parquet", ".pq": "parquet"}
_ROLE_NOTES = {
    "bars": "bar timestamps are bar-close times, as written in the file",
    "panel": "panel rows are dated by trading day and carry no intraday time",
    "indices": "index rows are dated by trading day and carry no intraday time",
    "lake": "lake bars carry close times; events carry ts_event and ts_init",
}
_CHUNK = 1 << 20
_DEFAULT_LICENCE = "unspecified: record the licence of the source with --licence"


class PackError(ValueError):
    """A pack cannot be built, read, verified, exported or loaded; the message says why."""


@dataclass(frozen=True)
class PackFile:
    """One described file.  ``path`` is relative to the pack root, with ``/`` separators."""

    path: str
    sha256: str
    bytes: int
    format: str
    role: str
    rows: int
    columns: tuple[str, ...]
    period: tuple[str, str] | None
    symbols: tuple[str, ...]
    licence: str
    redistribution: str
    source: str = ""  # catalog key when the file came from a catalogued source
    partition: Mapping[str, str] | None = None  # lake files only

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "format": self.format,
            "role": self.role,
            "rows": self.rows,
            "columns": list(self.columns),
            "period": None
            if self.period is None
            else {"start": self.period[0], "end": self.period[1]},
            "symbols": list(self.symbols),
            "licence": self.licence,
            "redistribution": self.redistribution,
            "source": self.source,
            "partition": None if self.partition is None else dict(sorted(self.partition.items())),
        }

    @property
    def redistributable(self) -> bool:
        return self.redistribution == "allowed"


@dataclass(frozen=True)
class Pack:
    name: str
    files: tuple[PackFile, ...]
    description: str = ""
    point_in_time: tuple[str, ...] = ()
    created_from: tuple[Mapping[str, Any], ...] = ()  # volatile: not hashed

    def _body(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "description": self.description,
            "files": [f.to_dict() for f in self.files],
            "point_in_time": list(self.point_in_time),
        }

    @property
    def sha256(self) -> str:
        """Canonical hash of the manifest minus volatile fields (see the module docstring)."""
        return _digest(self._body())

    def to_dict(self) -> dict[str, Any]:
        doc = self._body()
        doc["created_from"] = [dict(c) for c in self.created_from]
        doc["pack_sha256"] = self.sha256
        return doc

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


@dataclass(frozen=True)
class FileCheck:
    path: str
    status: str  # "ok", "mismatch" or "missing"
    expected: str
    actual: str = ""
    redistributable: bool = False


@dataclass(frozen=True)
class PackReport:
    name: str
    pack_sha256: str
    checks: tuple[FileCheck, ...]
    allow_missing: bool = False
    problems: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        bad = [
            c
            for c in self.checks
            if c.status == "mismatch" or (c.status == "missing" and not self.allow_missing)
        ]
        return not bad and not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pack_sha256": self.pack_sha256,
            "ok": self.ok,
            "problems": list(self.problems),
            "files": [
                {
                    "path": c.path,
                    "status": c.status,
                    "expected_sha256": c.expected,
                    "actual_sha256": c.actual,
                }
                for c in self.checks
            ],
        }

    def describe(self) -> list[str]:
        out = list(self.problems)
        for c in self.checks:
            if c.status == "mismatch":
                out.append(
                    f"{c.path}: sha256 {c.actual[:12]} differs from the pack's {c.expected[:12]}"
                )
            elif c.status == "missing":
                hint = (
                    "" if c.redistributable else " (not redistributable: obtain it from its source)"
                )
                out.append(f"{c.path}: file not found{hint}")
        return out


def _digest(body: Any) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


# --------------------------------------------------------------------------- facts per file


def _parse_moment(text: str, where: str) -> tuple[datetime, bool]:
    """``(moment, has_offset)``; timestamps with an offset are converted to UTC."""
    try:
        moment = datetime.fromisoformat(text.strip())
    except ValueError:
        raise PackError(f"{where}: {text!r} is not an ISO-8601 date or timestamp") from None
    if moment.tzinfo is not None:
        return moment.astimezone(UTC), True
    return moment, False


def _facts_csv(path: Path, label: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if not header:
            raise PackError(f"{label}: csv file is empty")
        if len(set(header)) != len(header) or not all(header):
            raise PackError(f"{label}: header has empty or duplicate column names")
        t_idx = next((header.index(c) for c in _TIME_COLUMNS if c in header), None)
        s_idx = next((header.index(c) for c in _SYMBOL_COLUMNS if c in header), None)
        rows = 0
        symbols: set[str] = set()
        low: tuple[datetime, str] | None = None
        high: tuple[datetime, str] | None = None
        aware: bool | None = None
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise PackError(f"{label}: line {reader.line_num}: expected {len(header)} columns")
            rows += 1
            if s_idx is not None and row[s_idx]:
                symbols.add(row[s_idx])
            if t_idx is not None:
                text = row[t_idx]
                where = f"{label}: line {reader.line_num}, column {header[t_idx]!r}"
                moment, is_aware = _parse_moment(text, where)
                if aware is None:
                    aware = is_aware
                elif aware != is_aware:
                    raise PackError(f"{where}: mixes timestamps with and without a UTC offset")
                if low is None or moment < low[0]:
                    low = (moment, text.strip())
                if high is None or moment > high[0]:
                    high = (moment, text.strip())
    period = None if low is None or high is None else (low[1], high[1])
    return {
        "rows": rows,
        "columns": tuple(header),
        "period": period,
        "symbols": tuple(sorted(symbols)),
    }


def _facts_table(path: Path, label: str) -> dict[str, Any]:
    from vietquant.data.io import read_table

    table = read_table(path)
    names = table.columns
    t_name = next((c for c in _TIME_COLUMNS if c in names), None)
    s_name = next((c for c in _SYMBOL_COLUMNS if c in names), None)
    period = None
    if t_name is not None and len(table):
        values = [v for v in table[t_name] if v is not None]
        if values:
            period = (_iso(min(values)), _iso(max(values)))  # type: ignore[type-var]
    symbols = tuple(sorted({str(v) for v in table[s_name] if v is not None})) if s_name else ()
    return {"rows": len(table), "columns": tuple(names), "period": period, "symbols": symbols}


def _iso(value: object) -> str:
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat() if value.tzinfo else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _facts_lake(path: Path, time_column: str) -> dict[str, Any]:
    from vietquant.tables import require

    pq = require("pyarrow.parquet")
    pc = require("pyarrow.compute")
    parquet = pq.ParquetFile(path)
    names = tuple(parquet.schema_arrow.names)
    rows = int(parquet.metadata.num_rows)
    period = None
    if rows:
        if time_column not in names:
            raise PackError(f"{path.name}: lake file has no {time_column!r} column")
        bounds = pc.min_max(pq.read_table(path, columns=[time_column])[time_column]).as_py()
        if all(isinstance(v, int) for v in bounds.values()):  # int64 UTC nanoseconds
            period = tuple(
                datetime.fromtimestamp(bounds[k] / 1e9, UTC).isoformat() for k in ("min", "max")
            )
        else:
            period = (_iso(bounds["min"]), _iso(bounds["max"]))
    return {"rows": rows, "columns": names, "period": period}


def _role_of(columns: Iterable[str]) -> str:
    names = set(columns)
    if {"symbol", "open", "high", "low", "close"} <= names and names & {"ts", "timestamp"}:
        return "bars"
    return "table"


# --------------------------------------------------------------------------- building


def _pack_path(root: Path, file: Path) -> str:
    try:
        rel = file.resolve().relative_to(root.resolve())
    except ValueError:
        raise PackError(f"{file}: lies outside the pack root {root}; pass --root") from None
    return rel.as_posix()


def _discover(inputs: Sequence[Path]) -> list[tuple[Path, str, dict[str, Any]]]:
    """``(file, kind, extra)`` for every input; kind in file, panel, lake."""
    found: list[tuple[Path, str, dict[str, Any]]] = []
    for item in inputs:
        if not item.exists():
            raise PackError(f"{item}: no such file or directory")
        if item.is_file():
            if item.suffix.lower() not in _SUFFIXES:
                raise PackError(f"{item}: only .csv, .parquet and .pq files can be packed")
            found.append((item, "file", {}))
            continue
        if (item / "panel.csv").is_file():
            meta: dict[str, Any] = {}
            manifest = item / "manifest.json"
            if manifest.is_file():
                try:
                    raw = json.loads(manifest.read_text(encoding="utf-8")).get("meta", {})
                except (OSError, ValueError):
                    raise PackError(f"{manifest}: unreadable panel manifest") from None
                meta = {k: raw[k] for k in ("source", "params", "notes") if k in raw}
            for name, role in (("panel.csv", "panel"), ("indices.csv", "indices")):
                if (item / name).is_file():
                    found.append((item / name, "panel", {"role": role, "meta": meta}))
            continue
        if any(p.is_dir() and p.name.startswith("kind=") for p in item.iterdir()):
            from vietquant.lake.catalog import dataset_for, list_partitions

            parts = list(list_partitions(item))
            if not parts:
                raise PackError(f"{item}: lake directory holds no Parquet partitions")
            for part in parts:
                for file in part.files():
                    found.append(
                        (
                            file,
                            "lake",
                            {
                                "time": dataset_for(part.dataset).time,
                                "partition": {
                                    "dataset": part.dataset,
                                    "interval": part.interval or "",
                                    "venue": part.venue,
                                    "symbol": part.symbol,
                                    "bucket": part.bucket,
                                },
                            },
                        )
                    )
            continue
        files = sorted(p for p in item.rglob("*") if p.is_file() and p.suffix.lower() in _SUFFIXES)
        if not files:
            raise PackError(f"{item}: no .csv or .parquet files found")
        found.extend((p, "file", {}) for p in files)
    return found


def _common_root(inputs: Sequence[Path]) -> Path:
    bases = [(p if p.is_dir() else p.parent).resolve() for p in inputs]
    return Path(os.path.commonpath([str(b) for b in bases]))


def _licence_for(
    path: str,
    default: tuple[str, str, str],
    overrides: Mapping[str, Mapping[str, str]],
) -> tuple[str, str, str]:
    licence, redistribution, source = default
    over = overrides.get(path)
    if over:
        licence = over.get("licence", licence)
        redistribution = over.get("redistribution", redistribution)
        _check_redistribution(redistribution, path)
    return licence, redistribution, source


def _check_redistribution(value: str, where: str) -> None:
    if value not in REDISTRIBUTION:
        raise PackError(
            f"{where}: redistribution {value!r} is not one of {', '.join(REDISTRIBUTION)}"
        )


def build_pack(
    name: str,
    inputs: Sequence[str | Path],
    *,
    root: str | Path | None = None,
    description: str = "",
    licence: str | None = None,
    redistribution: str | None = None,
    source: str | None = None,
    overrides: Mapping[str, Mapping[str, str]] | None = None,
    point_in_time: Sequence[str] = (),
    command: str | None = None,
) -> Pack:
    """Describe local files as a pack.

    ``inputs`` are bar files (CSV or Parquet), a studio panel directory, a lake directory or a
    directory of files.  ``root`` is the directory pack paths are relative to (default: the
    common parent of the inputs).  ``source`` names a catalog entry (``fred``, ``adapter:ssi``)
    whose licence summary and redistribution verdict become the default; an explicit
    ``redistribution`` that differs from the catalog's needs an explicit ``licence`` text that
    justifies it.  Without ``source`` the default is ``check terms``.  ``overrides`` maps a pack
    path to ``{"licence": ..., "redistribution": ...}``.  ``command`` is recorded in
    ``created_from`` (not hashed).
    """
    if not isinstance(name, str) or not name.strip() or len(name) > 120:
        raise PackError("name: a non-empty text of at most 120 characters")
    paths = [Path(p) for p in inputs]
    if not paths:
        raise PackError("inputs: give at least one file or directory")
    base = Path(root) if root is not None else _common_root(paths)
    if not base.is_dir():
        raise PackError(f"{base}: the pack root is not a directory")

    default_licence, default_redistribution, source_key = _DEFAULT_LICENCE, "check terms", ""
    entry = None
    if source is not None:
        try:
            entry = find_entries(build_catalog(), source=source)[0]
        except CatalogError as exc:
            raise PackError(f"source: {exc}") from None
        source_key = entry.key
        default_licence = (
            f"{entry.licence} ({entry.terms_url})" if entry.terms_url else entry.licence
        )
        default_redistribution = entry.redistribution
    if redistribution is not None:
        _check_redistribution(redistribution, "redistribution")
        if source is not None and redistribution != default_redistribution and not licence:
            raise PackError(
                f"redistribution: the catalog says {default_redistribution!r} for {source_key}; "
                "to assert another value pass --licence with the terms that allow it"
            )
        default_redistribution = redistribution
    if licence is not None:
        if not licence.strip():
            raise PackError("licence: must not be empty")
        default_licence = licence
    default = (default_licence, default_redistribution, source_key)
    overrides = overrides or {}

    files: list[PackFile] = []
    notes: list[str] = list(point_in_time)
    created_from: list[dict[str, Any]] = []
    seen: set[str] = set()
    for file, kind, extra in _discover(paths):
        rel = _pack_path(base, file)
        if rel in seen:
            raise PackError(f"{rel}: listed twice; each file may be packed once")
        seen.add(rel)
        label = rel
        fmt = _SUFFIXES[file.suffix.lower()]
        digest, size = _sha256_file(file)
        if kind == "lake":
            facts = _facts_lake(file, extra["time"])
            role = "lake"
            partition = dict(extra["partition"])
            facts["symbols"] = (partition["symbol"],)
        else:
            facts = _facts_csv(file, label) if fmt == "csv" else _facts_table(file, label)
            role = extra.get("role") or _role_of(facts["columns"])
            partition = None
        if kind == "panel" and extra.get("meta"):
            created_from.append({"kind": "studio_panel", "file": rel, "meta": extra["meta"]})
        lic, redist, src = _licence_for(rel, default, overrides)
        files.append(
            PackFile(
                path=rel,
                sha256=digest,
                bytes=size,
                format=fmt,
                role=role,
                rows=facts["rows"],
                columns=tuple(facts["columns"]),
                period=facts["period"],
                symbols=tuple(facts["symbols"]),
                licence=lic,
                redistribution=redist,
                source=src,
                partition=partition,
            )
        )
        note = _ROLE_NOTES.get(role)
        if note and note not in notes:
            notes.append(note)
    unknown = sorted(set(overrides) - seen)
    if unknown:
        raise PackError(f"overrides: {', '.join(unknown)} is not a packed file")
    if entry is not None and entry.point_in_time_note:
        notes.append(f"{entry.key}: {entry.point_in_time_note}")
    files.sort(key=lambda f: f.path)
    created_from.append({"kind": "command", "command": command or "vietquant.data.pack.build_pack"})
    created_from.extend({"kind": "input", "path": str(p)} for p in paths)
    return Pack(
        name=name.strip(),
        files=tuple(files),
        description=description,
        point_in_time=tuple(notes),
        created_from=tuple(created_from),
    )


def write_pack(pack: Pack, path: str | Path) -> Path:
    """Write ``pack.json`` (a directory gets ``pack.json`` inside it)."""
    target = Path(path)
    if target.suffix.lower() != ".json":
        target = target / "pack.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(pack.to_json(), encoding="utf-8")
    return target


# --------------------------------------------------------------------------- reading


_TOP = {
    "schema",
    "name",
    "description",
    "files",
    "point_in_time",
    "created_from",
    "pack_sha256",
}
_FILE_KEYS = {
    "path",
    "sha256",
    "bytes",
    "format",
    "role",
    "rows",
    "columns",
    "period",
    "symbols",
    "licence",
    "redistribution",
    "source",
    "partition",
}


def _safe_relative(path: object, where: str) -> str:
    if not isinstance(path, str) or not path or "\\" in path:
        raise PackError(f"{where}: a relative path with '/' separators")
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or posixpath.normpath(path) != path:
        raise PackError(f"{where}: {path!r} must be a normalised relative path inside the pack")
    return path


def _parse_file(raw: Any, i: int) -> PackFile:
    where = f"files[{i}]"
    if not isinstance(raw, Mapping):
        raise PackError(f"{where}: expected an object")
    unknown = sorted(set(raw) - _FILE_KEYS)
    missing = sorted(_FILE_KEYS - set(raw))
    if unknown:
        raise PackError(f"{where}: unknown field(s) {', '.join(unknown)}")
    if missing:
        raise PackError(f"{where}: missing field(s) {', '.join(missing)}")
    path = _safe_relative(raw["path"], f"{where}.path")
    sha = raw["sha256"]
    if not isinstance(sha, str) or len(sha) != 64 or set(sha) - set("0123456789abcdef"):
        raise PackError(f"{where}.sha256: 64 lower-case hex digits")
    if raw["redistribution"] not in REDISTRIBUTION:
        raise PackError(f"{where}.redistribution: one of {', '.join(REDISTRIBUTION)}")
    if raw["role"] not in ROLES:
        raise PackError(f"{where}.role: one of {', '.join(ROLES)}")
    for key in ("bytes", "rows"):
        if isinstance(raw[key], bool) or not isinstance(raw[key], int) or raw[key] < 0:
            raise PackError(f"{where}.{key}: a non-negative whole number")
    for key in ("columns", "symbols"):
        if not isinstance(raw[key], list) or not all(isinstance(x, str) for x in raw[key]):
            raise PackError(f"{where}.{key}: a list of text")
    period = raw["period"]
    if period is not None:
        if not isinstance(period, Mapping) or set(period) != {"start", "end"}:
            raise PackError(f"{where}.period: null or {{start, end}}")
        period = (str(period["start"]), str(period["end"]))
    part = raw["partition"]
    if part is not None and not (
        isinstance(part, Mapping) and all(isinstance(v, str) for v in part.values())
    ):
        raise PackError(f"{where}.partition: null or an object of text")
    for key in ("format", "licence", "source"):
        if not isinstance(raw[key], str):
            raise PackError(f"{where}.{key}: expected text")
    return PackFile(
        path=path,
        sha256=sha,
        bytes=raw["bytes"],
        format=raw["format"],
        role=raw["role"],
        rows=raw["rows"],
        columns=tuple(raw["columns"]),
        period=period,
        symbols=tuple(raw["symbols"]),
        licence=raw["licence"],
        redistribution=raw["redistribution"],
        source=raw["source"],
        partition=None if part is None else dict(part),
    )


def read_pack(path: str | Path) -> Pack:
    """Read and validate a manifest (a directory means its ``pack.json``).

    The stored ``pack_sha256`` is recomputed: an edited manifest raises :class:`PackError`.
    """
    target = Path(path)
    if target.is_dir():
        target = target / "pack.json"
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except OSError:
        raise PackError(f"{target}: cannot read the pack manifest") from None
    except ValueError:
        raise PackError(f"{target}: not valid JSON") from None
    if not isinstance(raw, Mapping):
        raise PackError(f"{target}: expected a JSON object")
    if raw.get("schema") != SCHEMA:
        raise PackError(f"{target}: schema must be {SCHEMA!r}")
    unknown = sorted(set(raw) - _TOP)
    if unknown:
        raise PackError(f"{target}: unknown field(s) {', '.join(unknown)}")
    for key in ("name", "files", "point_in_time", "pack_sha256"):
        if key not in raw:
            raise PackError(f"{target}: missing field {key!r}")
    if not isinstance(raw["name"], str) or not raw["name"].strip():
        raise PackError(f"{target}: name must be non-empty text")
    if not isinstance(raw["files"], list) or not raw["files"]:
        raise PackError(f"{target}: files must be a non-empty list")
    if not isinstance(raw["point_in_time"], list) or not all(
        isinstance(n, str) for n in raw["point_in_time"]
    ):
        raise PackError(f"{target}: point_in_time must be a list of text")
    created = raw.get("created_from", [])
    if not isinstance(created, list) or not all(isinstance(c, Mapping) for c in created):
        raise PackError(f"{target}: created_from must be a list of objects")
    files = tuple(_parse_file(f, i) for i, f in enumerate(raw["files"]))
    paths = [f.path for f in files]
    if len(set(paths)) != len(paths):
        raise PackError(f"{target}: a path is listed twice")
    pack = Pack(
        name=raw["name"],
        files=files,
        description=str(raw.get("description", "")),
        point_in_time=tuple(raw["point_in_time"]),
        created_from=tuple(dict(c) for c in created),
    )
    if pack.sha256 != raw["pack_sha256"]:
        raise PackError(
            f"{target}: pack_sha256 does not match the manifest: it was edited after it was written"
        )
    return pack


def pack_sha256(path: str | Path) -> str:
    """The pack hash of a manifest, after validating it: the value for ``provenance.pack``."""
    return read_pack(path).sha256


def pack_provenance(path: str | Path) -> dict[str, str]:
    """``{"pack": <pack_sha256>, "pack_name": <name>}`` for a research card's provenance."""
    pack = read_pack(path)
    return {"pack": pack.sha256, "pack_name": pack.name}


# --------------------------------------------------------------------------- verify / export


def _root_of(path: str | Path, root: str | Path | None) -> Path:
    if root is not None:
        return Path(root)
    target = Path(path)
    return target if target.is_dir() else target.parent


def verify_pack(
    path: str | Path, *, root: str | Path | None = None, allow_missing: bool = False
) -> PackReport:
    """Re-hash the local copy of every described file.

    ``root`` is where the files live (default: the directory of ``pack.json``).  A file that is
    absent is ``missing`` (acceptable with ``allow_missing``, e.g. an exported pack that left
    out files whose licence forbids redistribution); one whose hash differs is ``mismatch``.
    A manifest edited after it was written raises :class:`PackError` from :func:`read_pack`.
    """
    pack = read_pack(path)
    base = _root_of(path, root)
    checks = []
    for f in pack.files:
        local = base / PurePosixPath(f.path)
        if not local.is_file():
            checks.append(FileCheck(f.path, "missing", f.sha256, "", f.redistributable))
            continue
        digest, _ = _sha256_file(local)
        status = "ok" if digest == f.sha256 else "mismatch"
        checks.append(FileCheck(f.path, status, f.sha256, digest, f.redistributable))
    return PackReport(pack.name, pack.sha256, tuple(checks), allow_missing)


def export_pack(
    path: str | Path,
    dest: str | Path,
    *,
    root: str | Path | None = None,
    skip_restricted: bool = False,
) -> list[str]:
    """Copy the files whose licence allows redistribution, plus ``pack.json``; returns the
    copied pack paths.

    Any file that is not ``allowed`` makes the export refuse with a message naming it, unless
    ``skip_restricted`` is set (then it is left out and the exported manifest still lists it, so
    the receiver can fetch it from its own source and verify it).  Every copied file is re-hashed
    while copying; existing files in ``dest`` are never overwritten.
    """
    pack = read_pack(path)
    base = _root_of(path, root)
    target = Path(dest)
    restricted = [f for f in pack.files if not f.redistributable]
    if restricted and not skip_restricted:
        lines = [f"{f.path} ({f.redistribution}; licence: {f.licence})" for f in restricted]
        raise PackError(
            "export refused: these files are not marked 'allowed' for redistribution: "
            + "; ".join(lines)
            + ". Share pack.json alone, or pass --skip-restricted to copy only the allowed files"
        )
    plan = []
    for f in pack.files:
        if not f.redistributable:
            continue
        src = base / PurePosixPath(f.path)
        if not src.is_file():
            raise PackError(f"{f.path}: file not found under {base}")
        out = target / PurePosixPath(f.path)
        if out.exists():
            raise PackError(f"{out}: already exists; export never overwrites")
        plan.append((f, src, out))
    manifest_out = target / "pack.json"
    if manifest_out.exists():
        raise PackError(f"{manifest_out}: already exists; export never overwrites")
    copied: list[str] = []
    for f, src, out in plan:
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_name(out.name + ".part")
        digest = hashlib.sha256()
        with src.open("rb") as r, partial.open("wb") as w:
            for chunk in iter(lambda: r.read(_CHUNK), b""):
                digest.update(chunk)
                w.write(chunk)
        if digest.hexdigest() != f.sha256:
            partial.unlink()
            raise PackError(f"{f.path}: local copy does not match the pack hash; not exported")
        shutil.move(partial, out)
        copied.append(f.path)
    target.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(pack.to_json(), encoding="utf-8")
    return copied


# --------------------------------------------------------------------------- loading


def _bar_close(day: date) -> int:
    from vietquant.core.domain import to_ns

    return to_ns(datetime.combine(day, PANEL_CLOSE_UTC, tzinfo=UTC))


def _decimal(value: object, where: str) -> Decimal:
    try:
        number = Decimal(str(value).strip())
    except InvalidOperation:
        raise PackError(f"{where}: {value!r} is not a number") from None
    if not number.is_finite():
        raise PackError(f"{where}: {value!r} is not finite")
    return number


def _panel_bars(file: Path, label: str, *, index: bool) -> list[Any]:
    from vietquant.core.domain import Bar
    from vietquant.data.io import read_table

    table = read_table(file, format="csv")
    sym_col = "index" if index else "symbol"
    bars = []
    for i, row in enumerate(table.rows()):
        where = f"{label}: row {i}"
        try:
            day = date.fromisoformat(str(row["date"]))
        except (KeyError, ValueError):
            raise PackError(f"{where}: column 'date' is not an ISO date") from None
        symbol = row.get(sym_col)
        if not isinstance(symbol, str) or not symbol:
            raise PackError(f"{where}: column {sym_col!r} is empty")
        close = _decimal(row.get("close"), f"{where}, column 'close'")
        values = []
        for column in ("open", "high", "low"):
            cell = row.get(column)
            values.append(
                close
                if cell in (None, "") and index
                else _decimal(cell, f"{where}, column {column!r}")
            )
        volume_cell = row.get("volume")
        volume = (
            Decimal(0)
            if volume_cell in (None, "")
            else _decimal(volume_cell, f"{where}, column 'volume'")
        )
        try:
            bars.append(
                Bar(symbol, _bar_close(day), values[0], values[1], values[2], close, volume)
            )
        except ValueError as exc:
            raise PackError(f"{where}: invalid bar ({exc})") from None
    return bars


def load_pack(
    path: str | Path, *, root: str | Path | None = None, verify: bool = True
) -> MarketData:
    """Load a pack's bar files as :class:`MarketData`, after checking every file hash.

    ``root`` is where the files live (default: the directory of ``pack.json``).  Mismatching or
    missing files raise :class:`PackError` naming them (``verify=False`` skips the hash check but
    never the manifest check; use it only for a pack you just built).  ``table`` and ``lake``
    files cannot be bars and raise.  Pair the result with :func:`pack_sha256` for
    ``provenance.pack`` of a card.
    """
    from vietquant.data.io import read_bars

    pack = read_pack(path)
    base = _root_of(path, root)
    if verify:
        report = verify_pack(path, root=base)
        if not report.ok:
            raise PackError("pack does not verify: " + "; ".join(report.describe()))
    bars: list[Any] = []
    for f in pack.files:
        local = base / PurePosixPath(f.path)
        if f.role == "bars":
            data = read_bars(local)
            bars.extend(b for s in data.symbols for b in data.rows(s))
        elif f.role in ("panel", "indices"):
            bars.extend(_panel_bars(local, f.path, index=f.role == "indices"))
        elif f.role == "lake":
            raise PackError(
                f"{f.path}: lake files are read with vietquant.lake.Lake, not load_pack"
            )
        else:
            raise PackError(
                f"{f.path}: role 'table' is not bars (columns: {', '.join(f.columns)}); "
                "it cannot be loaded as market data"
            )
    try:
        return MarketData.from_bars(bars)
    except ValueError as exc:
        raise PackError(f"pack {pack.name!r}: {exc}") from None


# --------------------------------------------------------------------------- display


def render_pack(pack: Pack) -> str:
    """Human-readable summary of a pack."""
    lines = [
        f"pack {pack.name}",
        f"pack_sha256 {pack.sha256}",
    ]
    if pack.description:
        lines.append(pack.description)
    lines.append(f"{len(pack.files)} file(s):")
    for f in pack.files:
        period = "-" if f.period is None else f"{f.period[0]} .. {f.period[1]}"
        syms = len(f.symbols)
        lines.append(
            f"  {f.path}  [{f.role}, {f.format}]  rows={f.rows}  symbols={syms}  period={period}"
        )
        lines.append(f"    sha256 {f.sha256}")
        lines.append(f"    redistribution: {f.redistribution}; licence: {f.licence}")
    if pack.point_in_time:
        lines.append("point-in-time notes:")
        lines.extend(f"  - {n}" for n in pack.point_in_time)
    return "\n".join(lines) + "\n"
