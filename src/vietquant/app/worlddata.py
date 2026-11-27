"""The World data page of the local app: macro providers, the point-in-time store, panels.

``WorldData`` is owned by :class:`~vietquant.app.server.AppServer`.  Read endpoints (``get``) open
the store read-only in spirit: they never create it, and a missing store answers with empty lists.
The two mutating calls (``fetch`` and ``sync``) start a background job that writes into the store
and report progress through ``job``.  Provider search is a ``POST`` only because it spends network
and key quota, so it gets the same request guards as the other actions.

Messages that reach the page never contain credentials: provider errors are scrubbed of the values
of the provider's environment variables, and a missing key names the variable instead.
"""

from __future__ import annotations

import csv
import importlib
import io
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from datetime import time as dtime
from typing import TYPE_CHECKING, Any

from vietquant.adapters.base import AdapterError
from vietquant.app.errors import ApiError
from vietquant.macro import regions
from vietquant.macro.model import MacroError, SeriesMeta, period_frequency, split_series_id
from vietquant.macro.provider import (
    MacroProviderInfo,
    get_macro_provider,
    list_macro_providers,
    macro_provider_info,
)
from vietquant.macro.store import MacroRow, MacroStore

if TYPE_CHECKING:
    from pathlib import Path

    from vietquant.app.server import AppServer

__all__ = ["CsvFile", "WorldData"]

log = logging.getLogger("vietquant.app")

DEFAULT_SEARCH_LIMIT = 50
MAX_SEARCH_LIMIT = 200
MAX_TEXT = 200
MAX_FETCH_SERIES = 20
MAX_SYNC_AREAS = 60
MAX_PANEL_AREAS = 250
MAX_AREA_TOKENS = 60
DEFAULT_VIEW_ROWS = 5_000
MAX_VIEW_ROWS = 20_000
MAX_LIST_SERIES = 500
MAX_REVISIONS = 500
MAX_JOBS = 20
MAX_SEARCHES = 4
_TOKEN = re.compile(r"[A-Za-z0-9+ ]{2,16}")
_SERIES_ID = re.compile(r"[^\s:]{1,64}:\S{1,200}")
_JOB_ID = re.compile(r"[0-9a-f]{16}")
_FAILED = "failed"
_DONE = "ok"

#: Region presets the page offers; ``areas`` are ISO3 codes or ``macro.regions`` group names.
#: ``Asia`` and ``Americas`` use the World Bank regions, which are today's classification.
REGION_PRESETS: tuple[dict[str, Any], ...] = (
    {"id": "asean", "label": "ASEAN", "areas": ["ASEAN"], "note": "Members on the as-of date."},
    {"id": "eu", "label": "EU", "areas": ["EU"], "note": "Members on the as-of date."},
    {"id": "g20", "label": "G20", "areas": ["G20"], "note": "Member states on the as-of date."},
    {
        "id": "asia",
        "label": "Asia",
        "areas": ["EAS", "SAS"],
        "note": "World Bank East Asia & Pacific plus South Asia, as classified today.",
    },
    {
        "id": "americas",
        "label": "Americas",
        "areas": ["NAC", "LCN"],
        "note": "World Bank North America plus Latin America & Caribbean, as classified today.",
    },
    {
        "id": "world",
        "label": "World",
        "areas": ["EAS", "ECS", "LCN", "MEA", "NAC", "SAS", "SSF"],
        "note": "Every World Bank region, as classified today.",
    },
)


@dataclass(frozen=True, slots=True)
class CsvFile:
    """A CSV download: the handler sends it as an attachment."""

    name: str
    text: str


def _first(query: dict[str, list[str]], key: str) -> str | None:
    values = query.get(key)
    return values[0] if values else None


def _text(value: object, name: str, *, required: bool = True, limit: int = MAX_TEXT) -> str:
    if value is None or value == "":
        if required:
            raise ApiError(400, "invalid_config", f"{name} is required.", name)
        return ""
    if not isinstance(value, str) or len(value) > limit or "\0" in value:
        raise ApiError(
            400, "invalid_config", f"{name} must be text of up to {limit} characters.", name
        )
    return value.strip()


def _instant(value: object, name: str = "as_of") -> datetime | None:
    """A bare date means 00:00 UTC (like ``vietquant macro --as-of``)."""
    text = _text(value, name, required=False, limit=40)
    if not text:
        return None
    try:
        if len(text) <= 10:
            return datetime.combine(date.fromisoformat(text), dtime.min, UTC)
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ApiError(
            400, "invalid_config", f"{name} must be an ISO date (2025-03-31) or datetime.", name
        ) from None
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _period(value: object, name: str) -> str | None:
    text = _text(value, name, required=False, limit=16)
    if not text:
        return None
    try:
        period_frequency(text)
    except MacroError as exc:
        raise ApiError(400, "invalid_config", f"{name}: {exc}", name) from None
    return text


def _flag(value: object) -> bool:
    return str(value).lower() in ("1", "true", "yes", "on")


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _meta(meta: SeriesMeta) -> dict[str, Any]:
    return {
        "id": meta.id,
        "provider": meta.provider,
        "code": meta.code,
        "title": meta.title[:300],
        "frequency": meta.frequency,
        "unit": meta.unit,
        "area": meta.area,
        "concept": meta.concept,
        "seasonal": meta.seasonal,
        "scale": meta.scale,
        "source_url": meta.source_url,
        "license": meta.license,
        "notes": list(meta.notes),
    }


def _row(row: MacroRow) -> dict[str, Any]:
    return {
        "period": row.period,
        "period_end": row.period_end.isoformat(),
        "value": str(row.value),
        "available_at": _stamp(row.available_at),
        "pit": row.pit,
        "revision": row.revision,
    }


def _plain(value: object) -> object:
    """JSON-ready form of one table cell: exact text for numbers, ISO for dates."""
    if isinstance(value, datetime):
        return _stamp(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return value
    return str(value)


_FORMULA = ("=", "+", "-", "@", "\t", "\r")


def _safe_cell(value: object, *, text: bool) -> object:
    """Keep spreadsheets from running a provider-supplied title as a formula."""
    if text and isinstance(value, str) and value.startswith(_FORMULA):
        return "'" + value
    return value


def _csv(header: list[str], rows: Iterable[list[object]], text_columns: set[str]) -> str:
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(
            [_safe_cell(v, text=h in text_columns) for h, v in zip(header, row, strict=True)]
        )
    return out.getvalue()


def _scrub(message: str) -> str:
    """Remove the values of every registered provider's key variables from a message."""
    for info in list_macro_providers().values():
        for name in info.env:
            secret = os.environ.get(name)
            if secret and len(secret) >= 4:
                message = message.replace(secret, "***")
    return message[:600]


def _missing_keys(info: MacroProviderInfo) -> list[str]:
    if not info.requires_key:
        return []
    return [name for name in info.env if not os.environ.get(name)]


def _key_message(info: MacroProviderInfo, missing: list[str]) -> str:
    names = " and ".join(missing)
    return (
        f"{info.title} needs an API key: set the environment variable {names}, "
        "then restart `vietquant app`."
    )


def _concepts_module() -> Any | None:
    """``vietquant.macro.concepts`` once it exists in this build, else ``None``."""
    try:
        return importlib.import_module("vietquant.macro.concepts")
    except ModuleNotFoundError as exc:
        if exc.name == "vietquant.macro.concepts":
            return None
        raise


class _Job:
    """One background write into the store."""

    def __init__(self, kind: str, title: str, total: int) -> None:
        self.id = uuid.uuid4().hex[:16]
        self.kind = kind
        self.title = title
        self.status = "running"
        self.done = 0
        self.total = total
        self.rows: list[dict[str, Any]] = []
        self.error = ""
        self.started = time.time()
        self.finished = 0.0
        self._lock = threading.Lock()

    def add(self, row: dict[str, Any], done: int | None = None) -> None:
        with self._lock:
            self.rows.append(row)
            self.done = len(self.rows) if done is None else done

    def progress(self, done: int, total: int) -> None:
        with self._lock:
            self.done, self.total = done, total

    def finish(self, error: str = "") -> None:
        with self._lock:
            self.error = error
            self.status = "failed" if error else "done"
            self.finished = time.time()

    def view(self) -> dict[str, Any]:
        with self._lock:
            failed = sum(1 for r in self.rows if r["status"] == _FAILED)
            return {
                "id": self.id,
                "kind": self.kind,
                "title": self.title,
                "status": self.status,
                "done": self.done,
                "total": self.total,
                "ok": len(self.rows) - failed,
                "failed": failed,
                "rows": list(self.rows),
                "error": self.error,
                "seconds": round((self.finished or time.time()) - self.started, 1),
            }


class WorldData:
    """Endpoints behind the World data page; ``path`` is the macro store file."""

    def __init__(self, app: AppServer, path: Path) -> None:
        self.app = app
        self.path = path
        self._jobs: OrderedDict[str, _Job] = OrderedDict()
        self._jobs_lock = threading.Lock()
        self._searches = threading.BoundedSemaphore(MAX_SEARCHES)

    # ------------------------------------------------------------------ store access
    def _open(self, *, create: bool = False) -> MacroStore | None:
        if not create and not self.path.exists():
            return None
        try:
            return MacroStore(self.path)
        except (sqlite3.Error, OSError, MacroError):
            log.exception("macro store could not be opened")
            raise ApiError(
                500, "store_error", "The macro store could not be opened. See the server log."
            ) from None

    def _series(self, store: MacroStore, query: dict[str, list[str]]) -> str:
        sid = _text(_first(query, "id"), "id")
        if not _SERIES_ID.fullmatch(sid):
            raise ApiError(400, "invalid_config", "id must look like provider:code.", "id")
        try:
            store.meta(sid)
        except MacroError:
            raise ApiError(
                404,
                "not_found",
                f"{sid} is not in the store yet. Search for it and press Fetch first.",
            ) from None
        return sid

    def _store_or_404(self, query: dict[str, list[str]]) -> tuple[MacroStore, str]:
        store = self._open()
        if store is None:
            raise ApiError(
                404, "not_found", "The macro store is empty. Search for a series and press Fetch."
            )
        try:
            return store, self._series(store, query)
        except BaseException:
            store.close()
            raise

    # ------------------------------------------------------------------ GET dispatch
    def get(self, path: str, query: dict[str, list[str]]) -> dict[str, Any] | CsvFile:
        name = path.removeprefix("/api/world/")
        try:
            handler = {
                "status": self.status,
                "providers": self.providers,
                "concepts": self.concepts,
                "regions": self.regions,
                "series": self.series_list,
                "series/view": self.series_view,
                "series/revisions": self.series_revisions,
                "series/fetches": self.series_fetches,
                "series/export": self.series_export,
                "panel": self.panel,
                "panel/export": self.panel_export,
                "job": self.job,
            }[name]
        except KeyError:
            raise ApiError(404, "not_found", "Not found.") from None
        try:
            return handler(query)
        except sqlite3.Error:
            log.exception("macro store failed")
            raise ApiError(500, "store_error", "The macro store could not be read.") from None

    def post(self, path: str, body: object) -> dict[str, Any]:
        name = path.removeprefix("/api/world/")
        if name == "search":
            return self.search(body)
        if name == "fetch":
            return self.fetch(body)
        if name == "sync":
            return self.sync(body)
        raise ApiError(404, "not_found", "Not found.")

    # ------------------------------------------------------------------ catalog-like reads
    def status(self, query: dict[str, list[str]]) -> dict[str, Any]:
        store = self._open()
        count = 0
        if store is not None:
            with store:
                count = len(store.list_series())
        return {
            "store": str(self.path),
            "exists": self.path.exists(),
            "series": count,
            "concepts": _concepts_module() is not None,
        }

    def providers(self, query: dict[str, list[str]]) -> dict[str, Any]:
        out = []
        for name, info in list_macro_providers().items():
            out.append(
                {
                    "name": name,
                    "title": info.title,
                    "coverage": info.coverage,
                    "areas": list(info.areas)[:40],
                    "requires_key": info.requires_key,
                    "env": list(info.env),
                    "key_present": (all(os.environ.get(e) for e in info.env) if info.env else None),
                    "free_tier": info.free_tier,
                    "terms_url": info.terms_url,
                    "docs_url": info.docs_url,
                    "license": info.license,
                    "vintages": info.vintages,
                    "verified": info.verified,
                    "notes": list(info.notes),
                }
            )
        return {"providers": out}

    def concepts(self, query: dict[str, list[str]]) -> dict[str, Any]:
        mod = _concepts_module()
        if mod is None:
            return {
                "available": False,
                "concepts": [],
                "note": "Concept panels are not part of this build.",
            }
        return {
            "available": True,
            "concepts": [
                {
                    "id": c.id,
                    "title": c.title,
                    "unit": c.unit,
                    "category": c.category,
                    "frequencies": list(c.frequencies),
                    "description": c.description,
                }
                for c in mod.list_concepts()
            ],
        }

    def regions(self, query: dict[str, list[str]]) -> dict[str, Any]:
        on_moment = _instant(_first(query, "on"), "on")
        on = on_moment.date() if on_moment else None
        try:
            groups = [
                {"name": n, "members": len(regions.members(n, on))} for n in regions.group_names()
            ]
            presets = [
                {**p, "members": len(regions.resolve(p["areas"], on))} for p in REGION_PRESETS
            ]
        except MacroError as exc:
            raise ApiError(400, "invalid_config", str(exc), "on") from None
        return {
            "groups": groups,
            "presets": presets,
            "on": (on or datetime.now(UTC).date()).isoformat(),
        }

    def series_list(self, query: dict[str, list[str]]) -> dict[str, Any]:
        store = self._open()
        if store is None:
            return {"series": [], "truncated": False}
        filters = {
            key: _text(_first(query, key), key, required=False, limit=80) or None
            for key in ("provider", "area", "concept", "query")
        }
        with store:
            try:
                found = store.list_series(**filters)
            except MacroError as exc:
                raise ApiError(400, "invalid_config", str(exc)) from None
        return {
            "series": [_meta(m) for m in found[:MAX_LIST_SERIES]],
            "truncated": len(found) > MAX_LIST_SERIES,
        }

    # ------------------------------------------------------------------ series
    def _view_args(self, query: dict[str, list[str]]) -> tuple[datetime | None, bool]:
        return _instant(_first(query, "as_of")), _flag(_first(query, "strict") or "0")

    def _visible(
        self, store: MacroStore, sid: str, at: datetime | None, strict: bool
    ) -> list[MacroRow]:
        return store.asof(sid, at, strict=strict) if at else store.latest(sid, strict=strict)

    def series_view(self, query: dict[str, list[str]]) -> dict[str, Any]:
        at, strict = self._view_args(query)
        raw = _first(query, "limit")
        if raw is not None and (not raw.isdigit() or not 1 <= int(raw) <= MAX_VIEW_ROWS):
            raise ApiError(400, "invalid_config", f"limit must be 1-{MAX_VIEW_ROWS}.", "limit")
        limit = int(raw) if raw else DEFAULT_VIEW_ROWS
        store, sid = self._store_or_404(query)
        with store:
            meta = store.meta(sid)
            rows = self._visible(store, sid, at, strict)
            first: dict[str, MacroRow] = {}
            counts: dict[str, int] = {}
            for r in store.history(sid, strict=strict):
                if at is not None and r.available_at > at:
                    continue
                first.setdefault(r.period, r)
                counts[r.period] = counts.get(r.period, 0) + 1
            fetches = store.fetch_log(sid)
        total = len(rows)
        rows = rows[-limit:]
        shown = {r.period for r in rows}
        pits: dict[str, int] = {}
        for r in rows:
            pits[r.pit] = pits.get(r.pit, 0) + 1
        return {
            "meta": _meta(meta),
            "as_of": _stamp(at) if at else None,
            "look_ahead": at is None,
            "strict": strict,
            "rows": [{**_row(r), "revisions": counts.get(r.period, 1)} for r in rows],
            "first": [
                _row(first[r.period]) for r in rows if r.period in shown and r.period in first
            ],
            "total": total,
            "truncated": total > limit,
            "pit": pits,
            "fetches": len(fetches),
            "last_fetch": _stamp(fetches[-1].fetched_at) if fetches else None,
            "revised": sum(1 for r in rows if counts.get(r.period, 1) > 1),
        }

    def series_revisions(self, query: dict[str, list[str]]) -> dict[str, Any]:
        period = _period(_first(query, "period"), "period")
        if period is None:
            raise ApiError(400, "invalid_config", "period is required.", "period")
        store, sid = self._store_or_404(query)
        with store:
            rows = store.revisions(sid, period)[:MAX_REVISIONS]
        return {"series_id": sid, "period": period, "rows": [_row(r) for r in rows]}

    def series_fetches(self, query: dict[str, list[str]]) -> dict[str, Any]:
        store, sid = self._store_or_404(query)
        with store:
            log_rows = store.fetch_log(sid)[-100:]
        return {
            "series_id": sid,
            "fetches": [
                {
                    "id": f.id,
                    "fetched_at": _stamp(f.fetched_at),
                    "source": str(f.citation.get("source", "")),
                    "endpoint": str(f.citation.get("endpoint", "")),
                    "content_hash": f.content_hash,
                    "points": f.points,
                    "new_periods": f.new_periods,
                    "revisions": f.revisions,
                    "unchanged": f.unchanged,
                    "warnings": list(f.warnings),
                }
                for f in log_rows
            ],
        }

    def series_export(self, query: dict[str, list[str]]) -> CsvFile:
        at, strict = self._view_args(query)
        history = _flag(_first(query, "revisions") or "0")
        store, sid = self._store_or_404(query)
        with store:
            if history:
                rows = [
                    r
                    for r in store.history(sid, strict=strict)
                    if at is None or r.available_at <= at
                ]
                rows.sort(key=lambda r: (r.period_end, r.period, r.available_at))
            else:
                rows = self._visible(store, sid, at, strict)
        header = ["series_id", "period", "period_end", "value", "available_at", "pit", "revision"]
        body = _csv(
            header,
            (
                [
                    sid,
                    r.period,
                    r.period_end.isoformat(),
                    str(r.value),
                    _stamp(r.available_at),
                    r.pit,
                    r.revision,
                ]
                for r in rows
            ),
            {"series_id", "revision"},
        )
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", sid)
        return CsvFile(f"vietquant-{safe}{'-revisions' if history else ''}.csv", body)

    # ------------------------------------------------------------------ search (POST)
    def search(self, body: object) -> dict[str, Any]:
        if not isinstance(body, dict) or set(body) - {"provider", "query", "limit"}:
            raise ApiError(400, "invalid_config", "Expected {provider, query, limit}.")
        name = _text(body.get("provider"), "provider", limit=64)
        query = _text(body.get("query"), "query")
        limit = body.get("limit", DEFAULT_SEARCH_LIMIT)
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 1 <= limit <= MAX_SEARCH_LIMIT
        ):
            raise ApiError(400, "invalid_config", f"limit must be 1-{MAX_SEARCH_LIMIT}.", "limit")
        info = self._info(name)
        missing = _missing_keys(info)
        if missing:
            raise ApiError(400, "missing_key", _key_message(info, missing), "provider")
        if not self._searches.acquire(blocking=False):
            raise ApiError(429, "busy", "Too many searches are running; try again shortly.")
        try:
            found = get_macro_provider(name).search(query, limit=limit)
        except AdapterError as exc:
            raise ApiError(502, "provider_error", f"{info.title}: {_scrub(str(exc))}") from None
        except ValueError as exc:  # MacroError is a ValueError
            raise ApiError(400, "invalid_config", _scrub(str(exc)), "query") from None
        except Exception:
            log.exception("macro search failed")
            raise ApiError(500, "search_failed", "The search failed. See the server log.") from None
        finally:
            self._searches.release()
        stored: set[str] = set()
        store = self._open()
        if store is not None:
            with store:
                stored = {m.id for m in store.list_series(provider=name)}
        return {
            "provider": name,
            "query": query,
            "series": [{**_meta(m), "in_store": m.id in stored} for m in found[:limit]],
        }

    @staticmethod
    def _info(name: str) -> MacroProviderInfo:
        try:
            return macro_provider_info(name)
        except ValueError:
            raise ApiError(404, "not_found", f"Unknown provider {name!r}.", "provider") from None

    # ------------------------------------------------------------------ panel
    def _areas(
        self, raw: object, on: date | None, *, cap: int
    ) -> tuple[list[str], tuple[str, ...]]:
        if isinstance(raw, str):
            tokens = [t.strip() for t in raw.split(",") if t.strip()]
        elif isinstance(raw, list) and all(isinstance(t, str) for t in raw):
            tokens = [t.strip() for t in raw if t.strip()]
        else:
            tokens = []
        if not tokens or len(tokens) > MAX_AREA_TOKENS:
            raise ApiError(
                400, "invalid_config", f"Pick 1-{MAX_AREA_TOKENS} countries or groups.", "areas"
            )
        if not all(_TOKEN.fullmatch(t) for t in tokens):
            raise ApiError(
                400, "invalid_config", "Areas are ISO3 codes (VNM) or group names (ASEAN).", "areas"
            )
        try:
            resolved = regions.resolve(tokens, on)
        except MacroError as exc:
            raise ApiError(400, "invalid_config", str(exc), "areas") from None
        if len(resolved) > cap:
            raise ApiError(
                400,
                "invalid_config",
                f"That region has {len(resolved)} countries; the limit here is {cap}.",
                "areas",
            )
        return tokens, resolved

    def _concept(self, mod: Any, concept_id: str) -> Any:
        try:
            return mod.concept(concept_id)
        except (KeyError, ValueError, LookupError):
            raise ApiError(
                400, "invalid_config", f"Unknown concept {concept_id!r}.", "concept"
            ) from None

    def _panel_data(self, query: dict[str, list[str]]) -> dict[str, Any]:
        mod = _concepts_module()
        if mod is None:
            raise ApiError(501, "unavailable", "Concept panels are not part of this build.")
        concept_id = _text(_first(query, "concept"), "concept", limit=64)
        at, strict = self._view_args(query)
        tokens, resolved = self._areas(
            _first(query, "areas"), at.date() if at else None, cap=MAX_PANEL_AREAS
        )
        concept = self._concept(mod, concept_id)
        store = self._open()
        if store is None:
            table = None
        else:
            with store:
                table = mod.world_panel(
                    store, concept_id, tokens, as_of=at, strict=strict, on=at.date() if at else None
                )
        rows = (
            [{k: _plain(v) for k, v in r.items()} for r in table.rows()]
            if table is not None
            else []
        )
        missing = list(getattr(table, "missing", ())) if table is not None else list(resolved)
        estimated = sum(1 for r in rows if r.get("pit") == "estimated")
        periods = sorted((str(r["period_end"]), str(r["period"])) for r in rows if r.get("period"))
        notes = []
        for token in tokens:
            for code, why in regions.disputed(token).items():
                notes.append(f"{code}: {why}")
        return {
            "concept": {"id": concept.id, "title": concept.title, "unit": concept.unit},
            "as_of": _stamp(at) if at else None,
            "look_ahead": at is None,
            "strict": strict,
            "areas": tokens,
            "requested": len(resolved),
            "rows": rows,
            "missing": missing,
            "coverage": {
                "countries": len(rows),
                "requested": len(resolved),
                "estimated": estimated,
                "estimated_share": (estimated / len(rows)) if rows else None,
                "oldest_period": periods[0][1] if periods else None,
                "newest_period": periods[-1][1] if periods else None,
            },
            "notes": notes,
        }

    def panel(self, query: dict[str, list[str]]) -> dict[str, Any]:
        return self._panel_data(query)

    def panel_export(self, query: dict[str, list[str]]) -> CsvFile:
        data = self._panel_data(query)
        header = [
            "area",
            "name",
            "series_id",
            "period",
            "period_end",
            "value",
            "unit",
            "available_at",
            "pit",
        ]
        body = _csv(
            header,
            ([r.get(c, "") for c in header] for r in data["rows"]),
            {"name", "series_id"},
        )
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", data["concept"]["id"])
        return CsvFile(f"vietquant-panel-{safe}.csv", body)

    # ------------------------------------------------------------------ jobs
    def job(self, query: dict[str, list[str]]) -> dict[str, Any]:
        jid = _text(_first(query, "id"), "id", limit=32)
        with self._jobs_lock:
            found = self._jobs.get(jid) if _JOB_ID.fullmatch(jid) else None
        if found is None:
            raise ApiError(404, "not_found", "No such job; it may have been dropped from memory.")
        return found.view()

    def _start(self, job: _Job, work: Any) -> dict[str, Any]:
        with self._jobs_lock:
            if any(j.status == "running" for j in self._jobs.values()):
                raise ApiError(
                    429,
                    "busy",
                    "A fetch is already running. Wait for it to finish, then try again.",
                )
            self._jobs[job.id] = job
            while len(self._jobs) > MAX_JOBS:
                self._jobs.popitem(last=False)

        def run() -> None:
            try:
                work(job)
                job.finish()
            except ApiError as exc:
                job.finish(exc.message)
            except Exception:
                log.exception("world data job failed")
                job.finish("The job failed unexpectedly. See the server log.")

        threading.Thread(target=run, name=f"world-{job.id}", daemon=True).start()
        return job.view()

    def fetch(self, body: object) -> dict[str, Any]:
        if not isinstance(body, dict) or set(body) - {"series", "start", "end"}:
            raise ApiError(
                400, "invalid_config", "Expected {series: [provider:code, ...], start, end}."
            )
        raw = body.get("series")
        if (
            not isinstance(raw, list)
            or not 1 <= len(raw) <= MAX_FETCH_SERIES
            or not all(isinstance(s, str) and _SERIES_ID.fullmatch(s) for s in raw)
        ):
            raise ApiError(
                400,
                "invalid_config",
                f"series is 1-{MAX_FETCH_SERIES} ids shaped like provider:code.",
                "series",
            )
        start, end = _period(body.get("start"), "start"), _period(body.get("end"), "end")
        ids = list(dict.fromkeys(raw))
        for sid in ids:  # fail the whole request early on an unusable provider
            info = self._info(split_series_id(sid)[0])
            missing = _missing_keys(info)
            if missing:
                raise ApiError(400, "missing_key", _key_message(info, missing), "series")
        store = self._open(create=True)
        assert store is not None
        store.close()
        job = _Job("fetch", f"Fetching {len(ids)} series", len(ids))
        return self._start(job, lambda j: self._run_fetch(j, ids, start, end))

    def _run_fetch(self, job: _Job, ids: list[str], start: str | None, end: str | None) -> None:
        try:
            store = MacroStore(self.path)
        except (sqlite3.Error, OSError, MacroError):
            log.exception("macro store could not be opened")
            raise ApiError(500, "store_error", "The macro store could not be opened.") from None
        with store:
            for sid in ids:
                if self.app._closing.is_set():
                    break
                job.add(self._fetch_one(store, sid, start, end))

    def _fetch_one(
        self, store: MacroStore, sid: str, start: str | None, end: str | None
    ) -> dict[str, Any]:
        row: dict[str, Any] = {"label": sid, "series_id": sid, "status": _FAILED, "message": ""}
        try:
            name, code = split_series_id(sid)
            provider = get_macro_provider(name)
            result = provider.fetch(code, start=start, end=end)
            report = store.ingest(result, lag=getattr(type(provider), "publication_lag", None))
        except AdapterError as exc:
            row["message"] = _scrub(str(exc))
        except ValueError as exc:  # MacroError is a ValueError
            row["message"] = _scrub(str(exc))
        except sqlite3.Error:
            log.exception("macro ingest failed")
            row["message"] = "The store rejected the data. See the server log."
        except Exception:
            log.exception("macro fetch failed")
            row["message"] = "Unexpected error. See the server log."
        else:
            row["status"] = _DONE
            kinds = ", ".join(f"{k} {v}" for k, v in report.by_pit.items() if v)
            row["message"] = (
                f"{report.points} points, {report.new_periods} new periods, "
                f"{report.revisions} revisions" + (f" ({kinds})" if kinds else "")
            )
            if report.warnings:
                row["message"] += _scrub("; " + "; ".join(report.warnings))
        return row

    def sync(self, body: object) -> dict[str, Any]:
        if not isinstance(body, dict) or set(body) - {"concept", "areas", "start", "as_of"}:
            raise ApiError(400, "invalid_config", "Expected {concept, areas, start, as_of}.")
        mod = _concepts_module()
        if mod is None:
            raise ApiError(501, "unavailable", "Concept panels are not part of this build.")
        concept_id = _text(body.get("concept"), "concept", limit=64)
        self._concept(mod, concept_id)
        on_moment = _instant(body.get("as_of"))
        on = on_moment.date() if on_moment else None
        tokens, resolved = self._areas(body.get("areas"), on, cap=MAX_SYNC_AREAS)
        start = _period(body.get("start"), "start")
        store = self._open(create=True)
        assert store is not None
        store.close()
        job = _Job("sync", f"Syncing {concept_id} for {len(resolved)} countries", len(resolved))
        return self._start(job, lambda j: self._run_sync(j, mod, concept_id, resolved, start, on))

    def _run_sync(
        self,
        job: _Job,
        mod: Any,
        concept_id: str,
        areas: tuple[str, ...],
        start: str | None,
        on: date | None,
    ) -> None:
        try:
            store = MacroStore(self.path)
        except (sqlite3.Error, OSError, MacroError):
            log.exception("macro store could not be opened")
            raise ApiError(500, "store_error", "The macro store could not be opened.") from None
        with store:
            try:
                report = mod.sync(
                    store,
                    [concept_id],
                    list(areas),
                    start=start,
                    on=on,
                    progress=job.progress,
                )
            except (AdapterError, ValueError) as exc:
                raise ApiError(502, "provider_error", _scrub(str(exc))) from None
        for concept, area, sid, status, message in report.rows:
            job.add(
                {
                    "label": f"{concept} \u00b7 {area}",
                    "series_id": sid,
                    "status": _DONE if sid else _FAILED,
                    "detail": str(status),
                    "message": _scrub(str(message)),
                },
                done=job.done,
            )
