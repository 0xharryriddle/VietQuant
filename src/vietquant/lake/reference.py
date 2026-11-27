"""Point-in-time snapshots of reference tables (listings, index members, price limits ...).

Reference data that a provider serves only as "now" (index membership, listings, sector codes)
has no history unless you keep it.  A :class:`ReferenceStore` keeps every fetch as an immutable
snapshot stamped with ``available_at`` - the moment it could first have been known - and answers
"what did we know at time T" with the newest snapshot not later than T::

    store = ReferenceStore("lake")
    store.write("index_members", table, key="VN30")            # available_at = max column value
    store.read("index_members", key="VN30", as_of=some_day)    # newest snapshot known by then

Layout (outside the bar/event datasets, ignored by :class:`vietquant.lake.Lake`)::

    <root>/kind=reference/name=<name>/key=<key>/available_at=<UTC>/part-<hash12>.parquet
    <root>/kind=reference/name=<name>/key=<key>/available_at=<UTC>/provenance.json

Parquet needs the ``vietquant[data]`` extra (pyarrow).  Identical content written again under the
same ``available_at`` is a no-op; different content under the same stamp is refused.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from vietquant.data.provenance import Citation, content_hash
from vietquant.lake.catalog import LakeError, encode
from vietquant.tables import Table, require

__all__ = ["ReferenceStore"]

_STAMP = "%Y%m%dT%H%M%S%fZ"


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime(_STAMP)


def _parse(text: str) -> datetime:
    return datetime.strptime(text, _STAMP).replace(tzinfo=UTC)


class ReferenceStore:
    """Immutable, append-only point-in-time snapshots under ``<root>/kind=reference``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _dir(self, name: str, key: str) -> Path:
        return self.root / "kind=reference" / f"name={encode(name)}" / f"key={encode(key)}"

    def write(
        self,
        name: str,
        table: Table,
        *,
        key: str = "_",
        available_at: datetime | None = None,
    ) -> Path:
        """Store ``table`` as the snapshot known at ``available_at`` and return its directory.

        ``available_at`` defaults to the largest value of the table's ``available_at`` column;
        a table without that column needs it passed.  A snapshot whose rows were not yet
        available at the stamp is refused (that would be look-ahead).
        """
        if len(table) == 0:
            raise LakeError(f"refusing to store an empty snapshot of {name!r}")
        column = table["available_at"] if "available_at" in table else ()
        if available_at is None:
            if not column:
                raise LakeError("pass available_at: the table has no available_at column")
            available_at = max(v for v in column if isinstance(v, datetime))  # type: ignore[type-var]
        if available_at.tzinfo is None:
            raise LakeError("available_at must be timezone-aware")
        late = [v for v in column if isinstance(v, datetime) and v > available_at]
        if late:
            raise LakeError(
                f"{len(late)} rows of {name!r} have available_at after the snapshot stamp "
                f"{available_at.isoformat()}"
            )
        digest = content_hash(table)
        folder = self._dir(name, key) / f"available_at={_stamp(available_at)}"
        existing = sorted(folder.glob("part-*.parquet")) if folder.is_dir() else []
        if existing:
            if existing[0].name == f"part-{digest[:12]}.parquet":
                return folder
            raise LakeError(
                f"a different snapshot of {name!r}/{key!r} already exists at {available_at}"
            )
        folder.mkdir(parents=True, exist_ok=True)
        table.to_parquet(folder / f"part-{digest[:12]}.parquet")
        citation = getattr(table, "citation", None)
        if isinstance(citation, Citation):
            (folder / "provenance.json").write_text(
                json.dumps(citation.to_dict(), sort_keys=True), encoding="utf-8"
            )
        return folder

    def stamps(self, name: str, *, key: str = "_") -> list[datetime]:
        """``available_at`` of every stored snapshot, oldest first."""
        base = self._dir(name, key)
        if not base.is_dir():
            return []
        found = []
        for child in base.iterdir():
            if child.is_dir() and child.name.startswith("available_at="):
                if any(child.glob("part-*.parquet")):
                    found.append(_parse(child.name.split("=", 1)[1]))
        return sorted(found)

    def read(self, name: str, *, key: str = "_", as_of: datetime | None = None) -> Table | None:
        """The newest snapshot with ``available_at <= as_of`` (newest overall when ``as_of`` is
        None); ``None`` when nothing was known yet."""
        if as_of is not None and as_of.tzinfo is None:
            raise LakeError("as_of must be timezone-aware")
        known = [s for s in self.stamps(name, key=key) if as_of is None or s <= as_of]
        if not known:
            return None
        folder = self._dir(name, key) / f"available_at={_stamp(known[-1])}"
        [part] = sorted(folder.glob("part-*.parquet"))
        arrow = require("pyarrow.parquet").read_table(str(part))
        return Table.from_frame(arrow, name=name)
