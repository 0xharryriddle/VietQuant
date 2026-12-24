"""MCP macro tools and resources: providers, concepts, regions, the point-in-time store.

Everything here reuses the code paths of ``vietquant macro`` (:mod:`vietquant.cli.macro`,
:mod:`vietquant.macro`).  Reading tools open the store **read-only** (SQLite ``mode=ro``);
only ``macro_fetch`` writes, and only when the operator started the server with
``--allow-network`` *and* ``--macro-store``.  API keys are read from the environment by the
providers and never appear in any output.
"""

from __future__ import annotations

import csv
import io
import os
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vietquant.macro.model import MacroError
from vietquant.mcp.registry import (
    Resource,
    ResourceContents,
    ResourceTemplate,
    ToolOutput,
)
from vietquant.mcp.tools import (
    _BOOL,
    _INT,
    _OBJ,
    _STR,
    Tool,
    ToolError,
    _obj,
    _out,
    sanitize,
)

if TYPE_CHECKING:
    from vietquant.macro.store import MacroStore
    from vietquant.mcp.tools import ResearchSession

__all__ = ["install", "series_points"]

MAX_FETCH_SERIES = 20
MAX_FETCH_PAIRS = 40
DEFAULT_LIMIT = 500
DEFAULT_SEARCH = 50
MAX_SEARCH = 200
JSON = "application/json"
CSV = "text/csv"

_NUM = {"type": "number"}
_STR_LIST = {"type": "array", "items": _STR}
_NO_STORE = (
    "no macro store is configured. The operator must start the server with "
    "`--macro-store PATH` (or set $VIETQUANT_MACRO) and may populate it with "
    "`vietquant macro fetch ... --store PATH` or with the macro_fetch tool "
    "(which also needs --allow-network)."
)
_ASOF_NOTE = (
    "Point-in-time view: each period shows the newest revision whose `available` instant is "
    "at or before as_of ({as_of}); revisions published later are invisible, so there is no "
    "look-ahead. pit_kind says how `available` was established: vintage/release (stated by the "
    "provider), captured (our own fetch time) or estimated (period end + a typical publication "
    "lag; strict=true excludes these)."
)
_ANNOT = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}


# --------------------------------------------------------------------------- store handle
class _Holder:
    """Per-session cache of the read-only store handle (one connection, guarded by a lock)."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.store: MacroStore | None = None
        self.path: Path | None = None


def _holder(session: ResearchSession) -> _Holder:
    holder = getattr(session, "_macro_holder", None)
    if holder is None:
        holder = _Holder()
        setattr(session, "_macro_holder", holder)  # noqa: B010 - session has no such field
    return holder


def _open_readonly(path: Path) -> MacroStore:
    """The store over a read-only connection: a reading tool never creates or migrates it."""
    from vietquant.macro.store import MacroStore

    if not path.expanduser().is_file():
        raise ToolError(
            f"macro store {str(path)!r} does not exist yet; populate it with "
            "`vietquant macro fetch SERIES --store PATH` or the macro_fetch tool "
            "(needs --allow-network)."
        )
    try:
        return MacroStore.open_readonly(path)
    except MacroError as exc:
        raise ToolError(f"{path} is not a readable VietQuant macro store: {exc}") from None


@contextmanager
def _reading(session: ResearchSession) -> Iterator[MacroStore]:
    path = session.options.macro_store
    if path is None:
        raise ToolError(_NO_STORE)
    holder = _holder(session)
    with holder.lock:
        if holder.store is None or holder.path != path:
            holder.store = _open_readonly(Path(path))
            holder.path = Path(path)
        yield holder.store


def _guard(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Turn store/domain errors into actionable ``ToolError``s."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except (MacroError, ValueError) as exc:
            raise ToolError(str(exc)) from None
        except sqlite3.Error as exc:
            raise ToolError(f"macro store error: {exc}") from None

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def _instant(text: str | None) -> datetime:
    from vietquant.cli.macro import _instant as parse

    moment = None if text is None else parse(text)
    return datetime.now(UTC) if moment is None else moment


def _z(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------------- static facts
def _providers_payload() -> dict[str, Any]:
    from vietquant.macro.provider import list_macro_providers

    out = []
    for name, info in list_macro_providers().items():
        out.append(
            {
                "name": name,
                "title": info.title,
                "keyless": not info.requires_key,
                "requires_key": info.requires_key,
                "env": [{"name": var, "set": bool(os.environ.get(var))} for var in info.env],
                "coverage": info.coverage,
                "areas": list(info.areas),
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


def _chain_providers(concept_id: str) -> list[str]:
    """Providers of a concept's generic candidate chain, in order of preference."""
    from vietquant.macro import concepts as mod

    patterns: list[str] = [t.pattern for t in mod._EUROSTAT.get(concept_id, ())]
    patterns += list(mod._EURO_AREA.get(concept_id, ()))
    patterns += [t.pattern for t in mod._GLOBAL.get(concept_id, ())]
    return list(dict.fromkeys(p.split(":", 1)[0] for p in patterns))


def _concepts_payload(area: str | None = None, category: str | None = None) -> dict[str, Any]:
    from vietquant.macro.baskets import list_baskets
    from vietquant.macro.concepts import candidates, list_concepts

    out = []
    for c in list_concepts():
        if category and c.category != category:
            continue
        entry: dict[str, Any] = {
            "id": c.id,
            "title": c.title,
            "category": c.category,
            "unit": c.unit,
            "frequencies": list(c.frequencies),
            "description": c.description,
            "providers": _chain_providers(c.id),
        }
        if area:
            entry["area"] = area.upper()
            entry["chain"] = list(candidates(c.id, area.upper()))
        out.append(entry)
    baskets = [
        {**asdict(b), "concepts": list(b.concepts), "areas": list(b.areas)} for b in list_baskets()
    ]
    return {"concepts": out, "baskets": baskets}


def _group_members(group: str, on: date | None) -> list[dict[str, Any]]:
    from vietquant.macro import regions

    rows = []
    for code in regions.members(group, on):
        try:
            c = regions.country(code)
            rows.append({"code": code, "name": c.name, "region": c.region, "income": c.income})
        except ValueError:  # non-country member such as EUU
            rows.append({"code": code, "name": "", "region": "", "income": ""})
    return rows


def _regions_payload(group: str | None = None, on: str | None = None) -> dict[str, Any]:
    from vietquant.macro import regions

    day = date.fromisoformat(on) if on else None
    names = [group.upper()] if group else list(regions.group_names())
    out = []
    for name in names:
        members = _group_members(name, day)
        out.append(
            {
                "group": name,
                "count": len(members),
                "members": members if group else [m["code"] for m in members],
                "disputed": regions.disputed(name),
            }
        )
    return {"as_of": day.isoformat() if day else date.today().isoformat(), "groups": out}


# --------------------------------------------------------------------------- series
def _meta_dict(meta: Any) -> dict[str, Any]:
    data = asdict(meta)
    data["id"] = meta.id
    data["notes"] = list(meta.notes)
    return data


def _series_view(
    store: MacroStore,
    series: str,
    *,
    as_of: datetime | None,
    start: str | None,
    end: str | None,
    strict: bool,
    revisions: bool,
) -> tuple[Any, list[Any]]:
    meta = store.meta(series)
    table = store.to_table(
        series, as_of=as_of, start=start, end=end, strict=strict, all_revisions=revisions
    )
    return meta, list(table.rows())


def _series_payload(
    session: ResearchSession,
    series: str,
    *,
    as_of: str | None = None,
    start: str | None = None,
    end: str | None = None,
    strict: bool = False,
    include: str = "values",
    limit: int | None = None,
    fmt: str = "json",
) -> ToolOutput | dict[str, Any]:
    at = _instant(as_of)
    cap = min(limit or DEFAULT_LIMIT, session.options.max_rows)
    with _reading(session) as store:
        meta, rows = _series_view(
            store,
            series,
            as_of=at,
            start=start,
            end=end,
            strict=strict,
            revisions=include == "revisions",
        )
    total = len(rows)
    shown = rows[-cap:] if total > cap else rows
    points = [
        {
            "period": r["period"],
            "period_end": r["period_end"].isoformat(),
            "value": r["value"],
            "available": _z(r["available_at"]),
            "pit_kind": r["pit"],
            **({"revision": r["revision"]} if include == "revisions" else {}),
        }
        for r in shown
    ]
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["pit"]] = kinds.get(r["pit"], 0) + 1
    payload: dict[str, Any] = {
        "series": series,
        "meta": _meta_dict(meta),
        "as_of": _z(at),
        "strict": strict,
        "include": include,
        "counts": {
            "total": total,
            "returned": len(points),
            "truncated": total > len(points),
            "by_pit_kind": kinds,
        },
        "note": _ASOF_NOTE.format(as_of=_z(at))
        + (
            " Only the newest points are returned; narrow start/end or raise limit."
            if total > cap
            else ""
        ),
    }
    if fmt == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        header = ["period", "period_end", "value", "available", "pit_kind"]
        if include == "revisions":
            header.append("revision")
        writer.writerow(header)
        for p in points:
            writer.writerow([p[k] for k in header])
        payload["format"] = "csv"
        return ToolOutput(sanitize(payload), text=buffer.getvalue())
    payload["points"] = points
    return sanitize(payload)


def series_points(
    session: ResearchSession,
    series: str,
    *,
    as_of: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> tuple[dict[str, Any], list[tuple[str, float]]]:
    """``(meta, [(period_end ISO date, value)])`` of one series as known at ``as_of`` (default
    now), ordered by period end.  Raises ``ToolError`` without a store or for an unknown series."""
    at = _instant(as_of)
    try:
        with _reading(session) as store:
            meta, rows = _series_view(
                store, series, as_of=at, start=start, end=end, strict=False, revisions=False
            )
    except (MacroError, ValueError) as exc:
        raise ToolError(str(exc)) from None
    except sqlite3.Error as exc:
        raise ToolError(f"macro store error: {exc}") from None
    info = _meta_dict(meta)
    info["as_of"] = _z(at)
    return info, [(r["period_end"].isoformat(), float(r["value"])) for r in rows]


def _search(session: ResearchSession, args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.macro import regions

    limit = min(int(args.get("limit", DEFAULT_SEARCH)), MAX_SEARCH, session.options.max_rows)
    region = args.get("region")
    allowed = set(regions.resolve(region)) if region else None
    country = args.get("country")
    now = datetime.now(UTC)
    with _reading(session) as store:
        found = store.list_series(
            provider=args.get("provider"),
            area=country.upper() if country else None,
            concept=args.get("concept"),
            query=args.get("query"),
        )
        found = [
            m
            for m in found
            if (not args.get("frequency") or m.frequency == args["frequency"])
            and (allowed is None or m.area in allowed)
        ]
        results = []
        for meta in found[:limit]:
            rows = store.asof(meta.id, now)
            last = rows[-1] if rows else None
            results.append(
                {
                    "series": meta.id,
                    "title": meta.title,
                    "unit": meta.unit,
                    "frequency": meta.frequency,
                    "area": meta.area,
                    "concept": meta.concept,
                    "last_period": last.period if last else None,
                    "last_available": _z(max(r.available_at for r in rows)) if rows else None,
                    "pit_kind": last.pit if last else None,
                }
            )
    return sanitize(
        {
            "count": len(results),
            "matched": len(found),
            "truncated": len(found) > len(results),
            "series": results,
        }
    )


def _world(session: ResearchSession, args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.cli.macro import _csv_list, _on
    from vietquant.macro.concepts import world_panel

    ids = list(args.get("concepts") or [])
    if args.get("concept"):
        ids.insert(0, args["concept"])
    if not ids:
        raise ToolError(
            "give `concept` (one concept id) or `concepts` (a list); see macro_concepts"
        )
    areas = _csv_list(args["region"]) or []
    at = _instant(args.get("as_of"))
    rows: list[dict[str, Any]] = []
    missing: dict[str, list[str]] = {}
    with _reading(session) as store:
        for cid in dict.fromkeys(ids):
            table = world_panel(
                store,
                cid,
                areas,
                as_of=at,
                strict=bool(args.get("strict", False)),
                on=_on(args.get("on")),
                prefer=args.get("prefer", "fresh"),
            )
            for r in table.rows():
                available, period_end = r["available_at"], r["period_end"]
                assert isinstance(available, datetime) and isinstance(period_end, date)
                rows.append(
                    {
                        "country": r["area"],
                        "name": r["name"],
                        "concept": cid,
                        "value": r["value"],
                        "unit": r["unit"],
                        "period": r["period"],
                        "period_end": r["period_end"],
                        "available": r["available_at"],
                        "series": r["series_id"],
                        "frequency": r["frequency"],
                        "pit_kind": r["pit"],
                        "lag_days": (available.date() - period_end).days,
                    }
                )
            missing[cid] = list(table.missing)
    cap = session.options.max_rows
    return sanitize(
        {
            "as_of": _z(at),
            "region": args["region"],
            "rows": rows[:cap],
            "missing": missing,
            "counts": {
                "rows": len(rows),
                "returned": min(len(rows), cap),
                "missing": sum(len(v) for v in missing.values()),
            },
            "note": _ASOF_NOTE.format(as_of=_z(at))
            + " lag_days = days from period end to the instant the value became available. "
            "`missing` lists countries with no stored series for the concept; run macro_fetch "
            "(or `vietquant macro sync-concepts`) to fill them.",
        }
    )


# --------------------------------------------------------------------------- fetch
def _scrubber() -> Callable[[str], str]:
    from vietquant.macro.provider import list_macro_providers

    secrets = [
        value
        for info in list_macro_providers().values()
        for var in info.env
        if len(value := os.environ.get(var, "")) >= 4
    ]

    def scrub(text: str) -> str:
        for secret in secrets:
            text = text.replace(secret, "***")
        return text

    return scrub


def _fetch(session: ResearchSession, args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.adapters.base import AdapterError
    from vietquant.cli import macro as cli
    from vietquant.macro import concepts, regions
    from vietquant.macro.model import split_series_id
    from vietquant.macro.provider import macro_provider_info
    from vietquant.macro.store import MacroStore

    options = session.options
    if not options.allow_network or options.macro_store is None:
        raise ToolError(
            "macro_fetch is disabled: the operator must restart the server with "
            "`--allow-network` and `--macro-store PATH` (or $VIETQUANT_MACRO). "
            f"Currently allow_network={options.allow_network}, "
            f"macro_store={'set' if options.macro_store else 'not set'}. "
            "Reading tools still work on an existing store."
        )
    series = list(dict.fromkeys(args.get("series") or []))
    concept_id, region = args.get("concept"), args.get("region")
    if bool(concept_id) != bool(region):
        raise ToolError("`concept` and `region` must be given together")
    if not series and not concept_id:
        raise ToolError("give `series` (provider:code ids) and/or `concept` + `region`")
    if len(series) > MAX_FETCH_SERIES:
        raise ToolError(f"at most {MAX_FETCH_SERIES} series per call, got {len(series)}")
    start, end = args.get("start"), args.get("end")
    scrub = _scrubber()
    ingested: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    sync_report: dict[str, Any] | None = None
    with _holder(session).lock:
        try:
            store = MacroStore(options.macro_store)
        except (MacroError, sqlite3.Error, OSError) as exc:
            raise ToolError(
                f"cannot open macro store {options.macro_store}: {scrub(str(exc))}"
            ) from None
        try:
            for sid in series:
                try:
                    provider = split_series_id(sid)[0]
                    info = macro_provider_info(provider)
                    if info.requires_key and not any(os.environ.get(v) for v in info.env):
                        raise MacroError(
                            f"{provider} needs an API key: the operator must set "
                            f"{' or '.join(info.env) or 'its key'} in the server environment"
                        )
                    ingested.append(cli._ingest_one(store, sid, start, end).to_dict())
                except (AdapterError, MacroError, ValueError, OSError, sqlite3.Error) as exc:
                    errors.append({"series": sid, "error": scrub(str(exc)) or type(exc).__name__})
            if concept_id and region:  # given together: checked above
                concepts.concept(concept_id)
                codes = (
                    ("WLD",)
                    if region.strip().upper() == "WLD"
                    else regions.resolve([r for r in region.replace(" ", "").split(",") if r])
                )
                if len(codes) > MAX_FETCH_PAIRS:
                    raise ToolError(
                        f"region {region!r} has {len(codes)} countries; at most "
                        f"{MAX_FETCH_PAIRS} per call. Use a smaller group such as ASEAN."
                    )
                report = concepts.sync(
                    store,
                    [concept_id],
                    list(codes),
                    start=start,
                    provider_factory=lambda name: cli.make_provider(name),
                )
                sync_report = report.to_dict()
                for row in sync_report["rows"]:
                    row["message"] = scrub(row["message"])
        except (MacroError, ValueError) as exc:
            raise ToolError(scrub(str(exc))) from None
        finally:
            store.close()
    return sanitize(
        {
            "ingested": ingested,
            "errors": errors,
            "concept_sync": sync_report,
            "counts": {
                "ok": len(ingested) + (sync_report["ok"] if sync_report else 0),
                "failed": len(errors) + (sync_report["failed"] if sync_report else 0),
            },
            "note": "Rows are appended point-in-time: new values are stamped with their "
            "provider-stated, captured or estimated availability; nothing is overwritten.",
        }
    )


# --------------------------------------------------------------------------- install
def _series_resource(session: ResearchSession, fmt: str) -> Callable[[dict[str, str]], Any]:
    def read(variables: dict[str, str]) -> list[ResourceContents]:
        series = variables["series"]
        uri = f"vietquant://macro/series/{series.replace('/', '%2F')}.{fmt}"
        try:
            out = _series_payload(session, series, fmt=fmt)
        except ToolError:
            raise
        except (MacroError, ValueError, sqlite3.Error) as exc:
            raise ToolError(str(exc)) from None
        if isinstance(out, ToolOutput):
            return [ResourceContents(uri, CSV, text=out.text or "")]
        return [ResourceContents(uri, JSON, text=_json(out))]

    return read


def _json(value: Any) -> str:
    import json

    return json.dumps(sanitize(value), indent=2, sort_keys=True)


def _complete_series(session: ResearchSession) -> Callable[[str, str], list[str]]:
    def complete(argument: str, prefix: str) -> list[str]:
        if argument != "series":
            return []
        try:
            with _reading(session) as store:
                ids = [m.id for m in store.list_series()]
        except (ToolError, sqlite3.Error):
            return []
        needle = prefix.lower()
        return [i for i in ids if i.lower().startswith(needle)][:100]

    return complete


def _catalog(session: ResearchSession) -> dict[str, Any]:
    if session.options.macro_store is None:
        return {"series": [], "note": _NO_STORE}
    with _reading(session) as store:
        items = [
            {
                "series": m.id,
                "title": m.title,
                "frequency": m.frequency,
                "unit": m.unit,
                "area": m.area,
                "concept": m.concept,
            }
            for m in store.list_series()
        ]
    return {"series": items, "count": len(items)}


def install(session: ResearchSession) -> None:
    """Register the macro tools, resources and templates on ``session``."""
    point = _obj(
        {
            "period": _STR,
            "period_end": _STR,
            "value": _NUM,
            "available": _STR,
            "pit_kind": {"type": "string", "enum": ["vintage", "release", "captured", "estimated"]},
            "revision": _STR,
        },
        ["period", "period_end", "value", "available", "pit_kind"],
        extra=True,
    )
    as_of_arg = {
        "type": "string",
        "description": "ISO date or timestamp; a bare date means 00:00 UTC of that day "
        "(what was known before it began). Default: now.",
    }
    period_arg = {
        "type": "string",
        "description": "period such as 2020, 2020-Q1, 2020-03 or 2020-03-15",
    }

    def wrap(fn: Callable[[ResearchSession, dict[str, Any]], Any]) -> Callable[..., Any]:
        return _guard(lambda args: fn(session, args))

    tools = [
        Tool(
            "macro_providers",
            "Macro data providers",
            "List macro/micro data providers: whether they need an API key (keyless flag), the "
            "environment variable and whether it is set (never its value), coverage, licence "
            "and terms links.",
            _obj({}),
            _out({"providers": {"type": "array", "items": _OBJ}}, ["providers"]),
            lambda _args: _providers_payload(),
            _ANNOT,
        ),
        Tool(
            "macro_concepts",
            "Macro concepts",
            "List canonical macro concepts (cpi_yoy, policy_rate ...) with unit, frequencies and "
            "the provider chain in order of preference; pass `area` (ISO3) for that country's "
            "exact candidate series chain. Also lists the sync baskets.",
            _obj({"area": _STR, "category": _STR}),
            _out(
                {"concepts": {"type": "array", "items": _OBJ}, "baskets": {"type": "array"}},
                ["concepts"],
            ),
            _guard(lambda a: _concepts_payload(a.get("area"), a.get("category"))),
            _ANNOT,
        ),
        Tool(
            "macro_regions",
            "Regions and groups",
            "Country groups (ASEAN, G20, EU, OECD, euro area, income/region groups) with their "
            "members on an optional date. Without `group` lists every group with member codes.",
            _obj({"group": _STR, "on": {"type": "string", "description": "date YYYY-MM-DD"}}),
            _out({"groups": {"type": "array", "items": _OBJ}, "as_of": _STR}, ["groups"]),
            _guard(lambda a: _regions_payload(a.get("group"), a.get("on"))),
            _ANNOT,
        ),
        Tool(
            "macro_search",
            "Search stored macro series",
            "Search the local macro store (not the network): filter by text, provider, "
            "region/group or country, frequency and concept. Returns ids, titles, units, "
            "frequency, last period, last available instant and its pit kind.",
            _obj(
                {
                    "query": {"type": "string", "description": "substring of the id or title"},
                    "provider": _STR,
                    "region": {"type": "string", "description": "group or country, e.g. ASEAN"},
                    "country": {"type": "string", "description": "ISO3 code, e.g. VNM"},
                    "frequency": {"type": "string", "enum": ["A", "S", "Q", "M", "W", "D"]},
                    "concept": _STR,
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_SEARCH},
                }
            ),
            _out(
                {
                    "count": _INT,
                    "matched": _INT,
                    "truncated": _BOOL,
                    "series": {"type": "array", "items": _OBJ},
                },
                ["count", "series"],
            ),
            wrap(_search),
            _ANNOT,
        ),
        Tool(
            "macro_series",
            "Macro series, point in time",
            "One stored series as it was known at `as_of` (default now): meta and points "
            "{period, period_end, value, available, pit_kind}. `strict` drops estimated "
            "availability dates. include=revisions lists every visible revision. "
            "format=csv returns CSV text.",
            _obj(
                {
                    "series": {"type": "string", "description": "provider:code"},
                    "as_of": as_of_arg,
                    "start": period_arg,
                    "end": period_arg,
                    "strict": _BOOL,
                    "include": {"type": "string", "enum": ["values", "revisions"]},
                    "limit": {"type": "integer", "minimum": 1},
                    "format": {"type": "string", "enum": ["json", "csv"]},
                },
                ["series"],
            ),
            _out(
                {
                    "series": _STR,
                    "meta": _OBJ,
                    "as_of": _STR,
                    "points": {"type": "array", "items": point},
                    "counts": _OBJ,
                    "note": _STR,
                },
                ["series", "meta", "counts", "note"],
            ),
            wrap(
                lambda s, a: _series_payload(
                    s,
                    a["series"],
                    as_of=a.get("as_of"),
                    start=a.get("start"),
                    end=a.get("end"),
                    strict=bool(a.get("strict", False)),
                    include=a.get("include", "values"),
                    limit=a.get("limit"),
                    fmt=a.get("format", "json"),
                )
            ),
            _ANNOT,
        ),
        Tool(
            "macro_world",
            "Cross-country macro panel",
            "Latest value per country of a concept (or several) as known at `as_of`, across a "
            "region/group: rows {country, concept, value, period, available, series, lag_days}, "
            "plus countries with no stored data. Reads the local store only.",
            _obj(
                {
                    "concept": {"type": "string", "description": "concept id, see macro_concepts"},
                    "concepts": _STR_LIST,
                    "region": {
                        "type": "string",
                        "description": "comma-separated countries/groups, e.g. ASEAN,G20",
                    },
                    "as_of": as_of_arg,
                    "strict": _BOOL,
                    "on": {"type": "string", "description": "membership date YYYY-MM-DD"},
                    "prefer": {"type": "string", "enum": ["fresh", "chain"]},
                },
                ["region"],
            ),
            _out(
                {
                    "rows": {"type": "array", "items": _OBJ},
                    "missing": _OBJ,
                    "counts": _OBJ,
                    "as_of": _STR,
                    "note": _STR,
                },
                ["rows", "missing", "note"],
            ),
            wrap(_world),
            _ANNOT,
        ),
        Tool(
            "macro_fetch",
            "Fetch macro series into the store",
            "Network: fetch series from providers into the local point-in-time store. Needs the "
            "operator to have started the server with --allow-network and --macro-store. Give "
            "`series` (up to 20 provider:code ids) and/or `concept` + `region`. API keys are "
            "read from the server environment and never shown.",
            _obj(
                {
                    "series": {"type": "array", "items": _STR, "maxItems": MAX_FETCH_SERIES},
                    "concept": _STR,
                    "region": _STR,
                    "start": period_arg,
                    "end": period_arg,
                }
            ),
            _out(
                {
                    "ingested": {"type": "array", "items": _OBJ},
                    "errors": {"type": "array", "items": _OBJ},
                    "counts": _OBJ,
                },
                ["ingested", "errors", "counts"],
            ),
            wrap(_fetch),
            {
                "readOnlyHint": False,
                "destructiveHint": False,
                "idempotentHint": False,
                "openWorldHint": True,
            },
        ),
    ]
    for tool in tools:
        session.add_tool(tool)

    registry = session.registry
    static: list[tuple[str, str, str, str, Callable[[], Any]]] = [
        (
            "providers.json",
            "Macro providers",
            "Providers with key requirements, coverage and licences.",
            "macro-providers",
            _providers_payload,
        ),
        (
            "concepts.json",
            "Macro concepts",
            "Canonical concepts, units and provider chains; sync baskets.",
            "macro-concepts",
            _concepts_payload,
        ),
        (
            "regions.json",
            "Regions and groups",
            "Country groups with member codes (today).",
            "macro-regions",
            _regions_payload,
        ),
        (
            "catalog.json",
            "Macro store catalog",
            "Series in the configured macro store (empty when none).",
            "macro-catalog",
            lambda: _guard(_catalog)(session),
        ),
    ]
    for filename, title, description, name, build in static:
        uri = f"vietquant://macro/{filename}"
        registry.add_resource(
            Resource(
                uri,
                name,
                title,
                description,
                JSON,
                lambda uri=uri, build=build: [ResourceContents(uri, JSON, text=_json(build()))],
            )
        )
    for fmt, mime in (("json", JSON), ("csv", CSV)):
        registry.add_template(
            ResourceTemplate(
                f"vietquant://macro/series/{{series}}.{fmt}",
                f"macro-series-{fmt}",
                f"Macro series ({fmt.upper()})",
                "One stored series as known now (point in time). Encode '/' in ids as %2F.",
                mime,
                _guard(_series_resource(session, fmt)),
                _complete_series(session),
            )
        )
