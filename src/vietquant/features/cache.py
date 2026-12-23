"""A content-addressed, verified-on-read disk cache of evaluated expressions.

``ExprCache().evaluate("Mean($close, 20) / $close", data)`` evaluates once and stores the result
under a key made of

* the expression hash (:meth:`Expr.hash`: canonical form + engine semantics version + custom
  operator versions),
* the data fingerprint (:func:`vietquant.experiments.fingerprint` of the ``MarketData`` /
  ``Table``: every bar field), so any change to the input data changes the key,
* the symbol list, the concrete engine, and fingerprints of ``vwap`` / ``factor`` / ``groups`` /
  ``eligible``.

Entries live in ``$VIETQUANT_CACHE_DIR`` (default ``~/.vietquant/cache/expr``) as one file per
key: a magic line, a JSON header (key, canonical expression, symbols, row counts, payload
SHA-256) and the payload, little-endian ``int64`` timestamps and ``float64`` values stored as raw
bytes, so a hit returns the *same bits* as a recompute with the same engine (NaN included).

Every read verifies the magic, the key in the header, the row counts and the payload digest.  An
entry that fails is counted in ``stats.corrupt``, deleted and recomputed (``strict=True`` raises
:class:`CacheError` instead).  Writes are atomic (temporary file + rename).  With ``max_bytes``
the least recently used entries are evicted after a write.

Limits: the fingerprint of a large ``MarketData`` is computed on every call unless you pass
``fingerprint=`` yourself; the cache keys on the data you give it, so it cannot notice a changed
file that you did not reload.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vietquant.experiments.registry import fingerprint as data_fingerprint
from vietquant.features.expr import (
    EvalContext,
    Expr,
    Panel,
    compile_expr,
    resolve_engine,
)
from vietquant.tables import Table

__all__ = ["CacheError", "CacheStats", "ExprCache", "data_fingerprint", "default_directory"]

_MAGIC = b"VQEXPR2\n"
_VERSION = 2  # isolate v1 keys even for caller-supplied fingerprints
ENV_VAR = "VIETQUANT_CACHE_DIR"


class CacheError(RuntimeError):
    """A cache entry failed verification (only raised with ``strict=True``)."""


def default_directory() -> Path:
    """``$VIETQUANT_CACHE_DIR`` or ``~/.vietquant/cache/expr``."""
    override = os.environ.get(ENV_VAR)
    return (
        Path(override).expanduser() if override else Path.home() / ".vietquant" / "cache" / "expr"
    )


@dataclass(slots=True)
class CacheStats:
    hits: int = 0
    misses: int = 0
    corrupt: int = 0
    writes: int = 0


def _digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _fp_series(mapping: Mapping[str, Mapping[int, Any]] | str | None) -> str | None:
    if mapping is None or isinstance(mapping, str):
        return mapping
    return _digest({s: sorted((int(t), str(v)) for t, v in m.items()) for s, m in mapping.items()})


def _symbol_names(data: Any, symbols: Sequence[str] | None) -> tuple[str, ...]:
    if symbols is not None:
        return tuple(symbols)
    if isinstance(data, Table):
        return tuple(sorted({str(s) for s in data["symbol"]}))
    return tuple(data.symbols)


def _le(a: array) -> bytes:
    if sys.byteorder == "big":  # pragma: no cover
        a = array(a.typecode, a)
        a.byteswap()
    return a.tobytes()


def _from_le(typecode: str, raw: bytes) -> array:
    a = array(typecode)
    a.frombytes(raw)
    if sys.byteorder == "big":  # pragma: no cover
        a.byteswap()
    return a


class ExprCache:
    """Disk cache of evaluated expressions; see the module docstring."""

    def __init__(
        self,
        directory: str | Path | None = None,
        *,
        max_bytes: int | None = None,
        strict: bool = False,
    ) -> None:
        if max_bytes is not None and max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        self.directory = Path(directory).expanduser() if directory else default_directory()
        self.max_bytes = max_bytes
        self.strict = strict
        self.stats = CacheStats()

    # ---- keys and paths
    def key(
        self,
        expr: Expr | str,
        data: Any,
        symbols: Sequence[str] | None = None,
        *,
        vwap: Mapping[str, Mapping[int, Any]] | str | None = None,
        factor: Mapping[str, Mapping[int, Any]] | None = None,
        groups: Mapping[str, Mapping[str, str]] | None = None,
        eligible: Mapping[str, Sequence[bool]] | None = None,
        engine: str = "auto",
        fingerprint: str | None = None,
    ) -> str:
        """The content address of this evaluation."""
        compiled = compile_expr(expr) if isinstance(expr, str) else expr
        return _digest(
            {
                "v": _VERSION,
                "expr": compiled.hash(),
                "data": fingerprint if fingerprint is not None else data_fingerprint(data),
                "symbols": list(_symbol_names(data, symbols)),
                "engine": resolve_engine(engine),
                "vwap": _fp_series(vwap),
                "factor": _fp_series(factor),
                "groups": None
                if groups is None
                else _digest({k: dict(v) for k, v in groups.items()}),
                "eligible": None
                if eligible is None
                else _digest({s: [bool(b) for b in v] for s, v in eligible.items()}),
            }
        )

    def path(self, key: str) -> Path:
        return self.directory / f"{key}.vqx"

    def __len__(self) -> int:
        return sum(1 for _ in self.directory.glob("*.vqx")) if self.directory.is_dir() else 0

    def clear(self) -> int:
        """Delete every entry; returns how many were removed."""
        n = 0
        if self.directory.is_dir():
            for f in self.directory.glob("*.vqx"):
                f.unlink(missing_ok=True)
                n += 1
        return n

    # ---- evaluation
    def evaluate_panel(
        self,
        expr: Expr | str,
        data: Any,
        symbols: Sequence[str] | None = None,
        *,
        vwap: Mapping[str, Mapping[int, Any]] | str | None = None,
        factor: Mapping[str, Mapping[int, Any]] | None = None,
        groups: Mapping[str, Mapping[str, str]] | None = None,
        eligible: Mapping[str, Sequence[bool]] | None = None,
        engine: str = "auto",
        fingerprint: str | None = None,
    ) -> Panel:
        """Cached :meth:`Expr.evaluate_panel`; ``fingerprint`` skips hashing ``data`` again."""
        compiled = compile_expr(expr) if isinstance(expr, str) else expr
        names = _symbol_names(data, symbols)
        key = self.key(
            compiled, data, symbols, vwap=vwap, factor=factor, groups=groups,
            eligible=eligible, engine=engine, fingerprint=fingerprint,
        )  # fmt: skip
        hit = self._read(key, names)
        if hit is not None:
            self.stats.hits += 1
            return hit
        self.stats.misses += 1
        ctx = EvalContext(
            data, symbols, vwap=vwap, factor=factor, groups=groups, eligible=eligible, engine=engine
        )
        panel = ctx.panel(compiled)
        self._write(key, compiled, panel)
        return panel

    def evaluate(
        self, expr: Expr | str, data: Any, symbols: Sequence[str] | None = None, **kw: Any
    ) -> Table:
        """Cached :meth:`Expr.evaluate` (``symbol, ts, value``)."""
        return self.evaluate_panel(expr, data, symbols, **kw).to_table()

    # ---- storage
    def _read(self, key: str, symbols: tuple[str, ...]) -> Panel | None:
        path = self.path(key)
        try:
            blob = path.read_bytes()
        except FileNotFoundError:
            return None
        try:
            panel = self._decode(blob, key, symbols)
        except (ValueError, KeyError, struct.error, UnicodeDecodeError) as exc:
            self.stats.corrupt += 1
            path.unlink(missing_ok=True)
            if self.strict:
                raise CacheError(f"cache entry {path.name} failed verification: {exc}") from None
            return None
        os.utime(path)
        return panel

    @staticmethod
    def _decode(blob: bytes, key: str, symbols: tuple[str, ...]) -> Panel:
        if not blob.startswith(_MAGIC):
            raise ValueError("bad magic")
        offset = len(_MAGIC)
        (hlen,) = struct.unpack_from("<Q", blob, offset)
        offset += 8
        header = json.loads(blob[offset : offset + hlen].decode())
        payload = blob[offset + hlen :]
        if header["key"] != key or tuple(header["symbols"]) != symbols:
            raise ValueError("header does not match the requested key")
        counts = [int(c) for c in header["counts"]]
        if len(counts) != len(symbols) or len(payload) != 16 * sum(counts):
            raise ValueError("payload size does not match the row counts")
        if hashlib.sha256(payload).hexdigest() != header["payload_sha256"]:
            raise ValueError("payload digest mismatch")
        ts: list[tuple[int, ...]] = []
        vals: list[tuple[float, ...]] = []
        pos = 0
        for n in counts:
            ts.append(tuple(_from_le("q", payload[pos : pos + 8 * n])))
            pos += 8 * n
            vals.append(tuple(_from_le("d", payload[pos : pos + 8 * n])))
            pos += 8 * n
        return Panel(symbols, tuple(ts), tuple(vals))

    def _write(self, key: str, expr: Expr, panel: Panel) -> None:
        payload = b"".join(
            _le(array("q", t)) + _le(array("d", v))
            for t, v in zip(panel.ts_ns, panel.values, strict=True)
        )
        header = json.dumps(
            {
                "key": key,
                "expr": expr.canonical,
                "symbols": list(panel.symbols),
                "counts": [len(t) for t in panel.ts_ns],
                "payload_sha256": hashlib.sha256(payload).hexdigest(),
            },
            sort_keys=True,
        ).encode()
        self.directory.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(_MAGIC + struct.pack("<Q", len(header)) + header + payload)
            os.replace(tmp, self.path(key))
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self.stats.writes += 1
        self._evict()

    def _evict(self) -> None:
        if self.max_bytes is None:
            return
        files = sorted(self.directory.glob("*.vqx"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        for p in files[:-1]:  # never evict the newest entry
            if total <= self.max_bytes:
                break
            total -= p.stat().st_size
            p.unlink(missing_ok=True)
