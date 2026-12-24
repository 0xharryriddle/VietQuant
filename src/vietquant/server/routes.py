"""Route table, request/response types, built-in endpoints and the OpenAPI 3.1 document.

Extension point
---------------
Anything that wants to add endpoints (the live runtime node, for example) provides a function::

    def register_routes(table: RouteTable, server: ApiServer) -> None:
        table.add(
            "POST", "/nodes/{name}/halt", halt_handler,
            role="halt", summary="Halt a node", tags=("nodes",),
            response={"type": "object"},
        )
        server.hub.add_topic("node")  # WebSocket topics "node" and "node:<anything>"

and passes it to ``ApiServer(config, extensions=[register_routes])`` (or ``serve(...)``).  A
handler is ``async def handler(req: Request) -> dict | Response``; it may raise
:class:`ApiError`.  ``req.server.hub.publish(topic, event_dict, owner=None)`` pushes a
``runtime.events`` JSON dict to WebSocket subscribers; ``req.server.jobs.submit(...)`` runs
blocking work on the bounded job pool.  Every route registered is listed in ``/openapi.json``.
``role`` names the permission a route needs (:data:`vietquant.server.auth.PERMISSIONS`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import math
import platform
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from importlib import metadata
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

from vietquant.server.auth import PERMISSIONS, Principal

if TYPE_CHECKING:
    from vietquant.server.app import ApiServer

__all__ = [
    "ApiError",
    "Request",
    "Response",
    "Route",
    "RouteTable",
    "build_openapi",
    "dumps",
    "register_builtin_routes",
]

_MAX_ASYNC_NOTE = "Pass ?async=1 to get 202 and a job id instead of waiting."


class ApiError(Exception):
    """An expected failure with a fixed, client-safe message."""

    def __init__(
        self, status: int, code: str, message: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.headers = headers or {}


@dataclass(slots=True)
class Response:
    status: int = 200
    body: bytes = b""
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class Request:
    method: str
    path: str
    params: dict[str, str]
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes
    principal: Principal
    server: ApiServer
    ip: str = ""  # peer address of the connection

    def json(self) -> Any:
        """The decoded JSON body; a missing or malformed body is a 400."""
        if not self.body:
            raise ApiError(400, "invalid_json", "A JSON request body is required.")
        try:
            return json.loads(self.body)
        except (ValueError, RecursionError):
            raise ApiError(400, "invalid_json", "The request body is not valid JSON.") from None

    def flag(self, name: str) -> bool:
        values = self.query.get(name, [])
        if not values:
            return False
        if values[-1] not in ("0", "1", "true", "false"):
            raise ApiError(400, "invalid_query", f"Query parameter {name!r} must be 0 or 1.")
        return values[-1] in ("1", "true")


Handler = Callable[[Request], Awaitable["dict[str, Any] | Response"]]


@dataclass(frozen=True, slots=True)
class Route:
    method: str
    path: str
    handler: Handler
    role: str = "read"
    public: bool = False
    summary: str = ""
    tags: tuple[str, ...] = ()
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    status: int = 200
    query: tuple[tuple[str, str], ...] = ()  # (name, description) boolean-or-string parameters
    max_body: int | None = None  # tighter body limit than the server's, checked before reading
    media: dict[str, dict[str, Any]] | None = None  # success media types -> schema (not JSON)
    _pattern: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        parts = [
            f"(?P<{seg[1:-1]}>[^/]+)" if seg.startswith("{") else re.escape(seg)
            for seg in self.path.split("/")
        ]
        object.__setattr__(self, "_pattern", re.compile("/".join(parts)))

    @property
    def parameters(self) -> list[str]:
        return re.findall(r"\{([a-z_]+)\}", self.path)


class RouteTable:
    """Ordered routes; ``(method, path)`` pairs are unique."""

    def __init__(self) -> None:
        self._routes: list[Route] = []

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._routes)

    def add(
        self,
        method: str,
        path: str,
        handler: Handler,
        *,
        role: str = "read",
        public: bool = False,
        summary: str = "",
        tags: tuple[str, ...] = (),
        request: dict[str, Any] | None = None,
        response: dict[str, Any] | None = None,
        status: int = 200,
        query: tuple[tuple[str, str], ...] = (),
        max_body: int | None = None,
        media: dict[str, dict[str, Any]] | None = None,
    ) -> Route:
        if method not in ("GET", "POST", "PUT", "DELETE") or not path.startswith("/"):
            raise ValueError(f"invalid route {method} {path}")
        if role not in PERMISSIONS:
            raise ValueError(f"role must be one of {list(PERMISSIONS)}")
        if any(r.method == method and r.path == path for r in self._routes):
            raise ValueError(f"route {method} {path} is already registered")
        if not summary:
            raise ValueError(f"route {method} {path} needs a summary (it is published)")
        route = Route(
            method,
            path,
            handler,
            role,
            public,
            summary,
            tags,
            request,
            response,
            status,
            query,
            max_body,
            media,
        )
        self._routes.append(route)
        return route

    def match(self, method: str, path: str) -> tuple[Route | None, dict[str, str], list[str]]:
        """``(route, params, allowed_methods)``; ``route`` is None on 404 or 405."""
        allowed: list[str] = []
        for route in self._routes:
            found = route._pattern.fullmatch(path)
            if found is None:
                continue
            if route.method == method:
                return route, found.groupdict(), []
            allowed.append(route.method)
        return None, {}, sorted(set(allowed))


# ------------------------------------------------------------------------------ serialisation


def _default(value: object) -> object:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, PurePath):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, set | frozenset):
        return sorted(value, key=str)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def dumps(value: Any) -> bytes:
    """Compact JSON bytes; non-finite floats become ``null``."""
    try:
        text = json.dumps(value, separators=(",", ":"), allow_nan=False, default=_default)
    except ValueError:
        text = json.dumps(_finite(value), separators=(",", ":"), allow_nan=False, default=_default)
    return text.encode("utf-8")


def _json_ready(value: Any) -> Any:
    return json.loads(dumps(value))


# ------------------------------------------------------------------------------ config guards


def restrict_data(spec: object, workspace: str | None, where: str) -> None:
    """Allow only ``synthetic`` data or a workspace-relative ``csv``; no parquet/sql/plugins."""
    if not isinstance(spec, dict):
        return  # the config parser reports the shape error
    from vietquant.lab.untrusted import UNTRUSTED_DATA_FORMS

    extra = set(spec) - UNTRUSTED_DATA_FORMS
    if extra:
        raise ApiError(
            400,
            "invalid_config",
            f"{where}: the server accepts only 'synthetic' or workspace 'csv' data "
            f"(got {sorted(extra)}).",
        )
    if "csv" not in spec:
        return
    workspace_file(spec["csv"], workspace, f"{where}.csv")


def workspace_file(name: object, workspace: str | None, where: str) -> Path:
    """Resolve ``name`` inside the workspace; reject absolute, ``..`` and missing paths."""
    if workspace is None:
        raise ApiError(
            400, "invalid_config", f"{where} is disabled: start the server with --workspace."
        )
    bad = (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or "\0" in name
        or name.startswith(("/", "~"))
        or re.match(r"[A-Za-z]:", name) is not None
        or ".." in name.split("/")
    )
    if bad:
        raise ApiError(
            400, "invalid_config", f"{where} must be a relative path inside the workspace."
        )
    root = Path(workspace).resolve()
    target = (root / name).resolve()  # type: ignore[operator]
    if not target.is_relative_to(root) or not target.is_file():
        raise ApiError(400, "invalid_config", f"{where} was not found in the workspace.")
    return target


def lab_contain(workspace: str | None, *, allow_absolute: bool = False) -> Callable[..., str]:
    """The containment rule of the API server: every file is a workspace file."""
    from vietquant import lab

    return functools.partial(
        lab.contain_workspace_file, workspace=workspace, allow_absolute=allow_absolute
    )


def lab_guard(workspace: str | None) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """The post-parameter guard of a search over an untrusted config (picklable); re-checks the
    spec of every trial, since search parameters rewrite the config after the first check."""
    from vietquant import lab

    return functools.partial(
        lab.guard_untrusted_config, contain=lab_contain(workspace, allow_absolute=True)
    )


def restrict_lab_files(config: dict[str, Any], workspace: str | None) -> dict[str, Any]:
    """Sanitised copy of a lab-like config for the API: ``study``, ``macro`` and stores are
    refused; every file (``data``, ``execution.detail.bars``, ``*_file`` and path keys anywhere,
    nested strategies included) must be a workspace file and is rewritten to its resolved path."""
    from vietquant import lab

    try:
        return lab.guard_untrusted_config(config, lab_contain(workspace))  # type: ignore[no-any-return]
    except lab.LabConfigError as exc:
        raise ApiError(400, "invalid_config", str(exc)) from None


def _config_object(req: Request) -> dict[str, Any]:
    config = req.json()
    if not isinstance(config, dict):
        raise ApiError(400, "invalid_config", "The request body must be a JSON object.")
    return config


async def _run(req: Request, kind: str, fn: Callable[[], dict[str, Any]]) -> dict | Response:
    """Run blocking ``fn`` on the job pool; wait for it unless ``?async=1``."""
    from vietquant.data.io import untrusted_sql

    def confined() -> dict[str, Any]:
        with untrusted_sql():
            return fn()

    jobs = req.server.jobs
    assert jobs is not None  # ApiServer.start creates it before serving any request
    job = jobs.submit(kind, confined, req.principal.name)
    if req.flag("async"):
        return Response(202, dumps({"job": job.public()}), headers={"Location": f"/jobs/{job.id}"})
    await job.finished.wait()
    if job.error is not None:
        status, code, message = job.error
        raise ApiError(status, code, message)
    assert job.result is not None
    return {"job": job.id, **job.result}


# ------------------------------------------------------------------------------ handlers


def _version() -> str:
    try:
        return metadata.version("vietquant")
    except metadata.PackageNotFoundError:
        return "dev"


async def _health(req: Request) -> dict[str, Any]:
    return {"status": "ok"}


async def _version_handler(req: Request) -> dict[str, Any]:
    return {"version": _version(), "python": platform.python_version(), "api": 1}


async def _markets(req: Request) -> dict[str, Any]:
    """Every profile with its trading status (``suspended``, ``suspended_from``,
    ``halt_reason``): a market that ended, such as ``vn.hnx`` after 2026-12-23, says so."""
    from vietquant import markets
    from vietquant.markets.rulebook import halt_status

    out: list[dict[str, Any]] = []
    for market_id in markets.list_markets():
        try:
            rules = markets.get_market(market_id)
            status = halt_status(markets.get_rulebook(market_id))
        except Exception as exc:  # a profile that fails to build is reported, not hidden
            out.append({"id": market_id, "error": f"{type(exc).__name__}: {exc}"})
        else:
            out.append({"id": rules.id, "name": rules.name, "currency": rules.currency, **status})
    return {"markets": out}


async def _market(req: Request) -> dict[str, Any]:
    from vietquant import markets
    from vietquant.markets.rulebook import halt_status

    market_id = req.params["id"]
    if market_id not in markets.list_rulebooks():  # markets and ids like "vn.hnx->vn.hose"
        raise ApiError(404, "not_found", f"Unknown market {market_id!r}.")
    try:
        status = halt_status(markets.get_rulebook(market_id))
        rules = markets.resolve_market(market_id)
        return _json_ready({**rules.describe(), "id": market_id, **status})
    except Exception as exc:
        raise ApiError(500, "market_unavailable", f"{type(exc).__name__}: {exc}") from None


async def _providers(req: Request) -> dict[str, Any]:
    try:
        from vietquant import adapters
    except Exception as exc:
        raise ApiError(501, "not_available", f"Adapters are unavailable: {exc}") from None
    names = adapters.providers.names()
    out: list[dict[str, Any]] = []
    for name in names:
        try:
            info = adapters.provider_info(name)
        except Exception as exc:  # incomplete adapter modules are reported, not hidden
            out.append({"name": name, "error": f"{type(exc).__name__}: {exc}"})
        else:
            out.append({"name": name, **_json_ready(info)})
    return {"providers": out}


async def _strategies(req: Request) -> dict[str, Any]:
    from vietquant import lab

    return {"strategies": _json_ready(lab.strategy_catalog())}


def _workspace(req: Request) -> str | None:
    return req.server.config.workspace


async def _backtest(req: Request) -> dict | Response:
    config = _config_object(req)
    workspace = _workspace(req)
    config = restrict_lab_files(config, workspace)
    html = req.flag("html")

    def job() -> dict[str, Any]:
        from pathlib import Path

        from vietquant import lab
        from vietquant.viz import render_dashboard

        run = lab.run_backtest_config(config, base_dir=Path(workspace) if workspace else None)
        out: dict[str, Any] = {"summary": _json_ready(run.summary)}
        if html:
            out["html"] = render_dashboard(run.payload)
        return out

    return await _run(req, "backtest", job)


async def _regime_study(req: Request) -> dict | Response:
    config = _config_object(req)
    workspace = _workspace(req)
    config = restrict_lab_files(config, workspace)
    html = req.flag("html")

    def job() -> dict[str, Any]:
        from pathlib import Path

        from vietquant.regimes.study import run_regime_study
        from vietquant.viz import render_dashboard

        study = run_regime_study(config, base_dir=Path(workspace) if workspace else None)
        out: dict[str, Any] = {"summary": _json_ready(study.summary)}
        if html:
            out["html"] = render_dashboard(study.payload)
        return out

    return await _run(req, "regime-study", job)


async def _rl_experiment(req: Request) -> dict | Response:
    config = _config_object(req)
    workspace = _workspace(req)
    config = restrict_lab_files(config, workspace)
    from vietquant.app import server as app_server

    try:
        app_server._check_rl_limits(config)
    except app_server.ApiError as exc:
        raise ApiError(400, exc.code, exc.message) from None
    html = req.flag("html")

    def job() -> dict[str, Any]:
        from pathlib import Path

        from vietquant.rl.experiment import run_rl_experiment
        from vietquant.viz import render_dashboard

        experiment = run_rl_experiment(config, base_dir=Path(workspace) if workspace else None)
        out: dict[str, Any] = {"summary": _json_ready(experiment.summary)}
        if html:
            out["html"] = render_dashboard(experiment.payload)
        return out

    return await _run(req, "rl-experiment", job)


async def _jobs(req: Request) -> dict[str, Any]:
    jobs = req.server.jobs
    assert jobs is not None  # ApiServer.start creates it before serving any request
    return {"jobs": [job.public() for job in jobs.owned_by(req.principal.name)]}


async def _job(req: Request) -> dict[str, Any]:
    jobs = req.server.jobs
    assert jobs is not None  # ApiServer.start creates it before serving any request
    job = jobs.get(req.params["id"], req.principal.name)
    if job is None:
        raise ApiError(404, "not_found", "Unknown job.")
    return {"job": job.public(include_result=True)}


def _experiment_store(req: Request) -> Any:
    """The run registry in ``--experiments-dir``; no home-directory default on a shared server."""
    try:
        from vietquant.experiments import ExperimentStore
    except ModuleNotFoundError as exc:
        if exc.name not in ("vietquant.experiments", "vietquant.experiments.registry"):
            raise
        raise ApiError(501, "not_available", "vietquant.experiments is not installed.") from None
    root = req.server.config.experiments_dir
    if root is None:
        raise ApiError(501, "not_available", "Start the server with --experiments-dir.")
    from pathlib import Path

    return ExperimentStore(Path(root) / "experiments.db")


async def _experiments(req: Request) -> dict[str, Any]:
    from vietquant.experiments import ExperimentError, search

    store = _experiment_store(req)
    filters: dict[str, Any] = {
        key: req.query[key][-1] for key in ("kind", "status", "name") if key in req.query
    }
    if "tag" in req.query:
        filters["tag"] = req.query["tag"]
    try:
        limit = int(req.query.get("limit", ["100"])[-1])
    except ValueError:
        raise ApiError(400, "invalid_query", "limit must be an integer.") from None
    if not 1 <= limit <= 500:
        raise ApiError(400, "invalid_query", "limit must be between 1 and 500.")
    try:
        runs = await asyncio.to_thread(search, filters, store=store, limit=limit)
    except ExperimentError as exc:
        raise ApiError(400, "invalid_query", str(exc)) from None
    return {"experiments": [run.to_dict() for run in runs]}


async def _experiment(req: Request) -> dict[str, Any]:
    from vietquant.experiments import ExperimentError

    store = _experiment_store(req)
    try:
        run = await asyncio.to_thread(store.get, req.params["id"])
    except ExperimentError as exc:
        missing = "unknown run id" in str(exc)
        raise ApiError(
            404 if missing else 400, "not_found" if missing else "invalid_id", str(exc)
        ) from None
    return {"experiment": run.to_dict()}


# ------------------------------------------------------------------------------ macro (read-only)

_BINARY = {"type": "string", "format": "binary"}
_MACRO_ID = "series id '<provider>:<code>', URL-encoded (a '/' in the code is %2F)"
_MACRO_VIEW = (
    ("as_of", "ISO date (00:00 UTC) or timestamp: only what was public then; omit = look-ahead"),
    ("start", "first period, canonical (2015, 2015-Q1, 2015-03)"),
    ("end", "last period, canonical"),
)


def _query(req: Request, name: str) -> str | None:
    values = req.query.get(name)
    return values[-1] or None if values else None


def _macro_path(req: Request) -> str:
    path = req.server.config.macro_store
    if path is None:
        raise ApiError(
            409,
            "macro_store_not_configured",
            "No macro store is configured: start the server with --macro-store PATH "
            "(or set VIETQUANT_MACRO) and fill it with `vietquant macro fetch`.",
        )
    return path


async def _macro_call(req: Request, fn: Callable[[Any], Any]) -> Any:
    """Run ``fn(store)`` on a worker thread with the store opened read-only just for it."""
    from vietquant.macro.model import MacroError
    from vietquant.macro.store import MacroStore

    path = _macro_path(req)

    def work() -> Any:
        with MacroStore.open_readonly(path) as store:
            return fn(store)

    try:
        return await asyncio.to_thread(work)
    except MacroError as exc:
        missing = str(exc).startswith("unknown series")
        raise ApiError(
            404 if missing else 400, "not_found" if missing else "invalid_query", str(exc)
        ) from None
    except ValueError as exc:  # a malformed as_of
        raise ApiError(400, "invalid_query", str(exc)) from None


async def _macro_providers(req: Request) -> dict[str, Any]:
    from dataclasses import asdict

    from vietquant.macro.provider import list_macro_providers

    infos = list_macro_providers().values()
    return {"providers": [{**asdict(i), "areas": list(i.areas), "env": list(i.env)} for i in infos]}


async def _macro_concepts(req: Request) -> dict[str, Any]:
    from dataclasses import asdict

    from vietquant.macro.baskets import list_baskets
    from vietquant.macro.concepts import list_concepts

    return {
        "concepts": [{**asdict(c), "frequencies": list(c.frequencies)} for c in list_concepts()],
        "baskets": [
            {**asdict(b), "concepts": list(b.concepts), "areas": list(b.areas)}
            for b in list_baskets()
        ],
    }


async def _macro_regions(req: Request) -> dict[str, Any]:
    from vietquant.macro import regions

    try:
        on_text = _query(req, "on")
        on = date.fromisoformat(on_text) if on_text else None
        group = _query(req, "group")
        if group is None:
            return {"groups": {n: len(regions.members(n, on)) for n in regions.group_names()}}
        members = []
        for code in regions.members(group, on):
            try:
                c = regions.country(code)
                members.append(
                    {"code": code, "name": c.name, "region": c.region, "income": c.income}
                )
            except ValueError:  # non-country member such as EUU
                members.append({"code": code, "name": "", "region": "", "income": ""})
        return {"group": group, "members": members, "disputed": regions.disputed(group)}
    except ValueError as exc:
        raise ApiError(400, "invalid_query", str(exc)) from None


async def _macro_search(req: Request) -> dict[str, Any]:
    from vietquant.cli.macro import _meta_dict

    try:
        limit = int(_query(req, "limit") or "50")
    except ValueError:
        raise ApiError(400, "invalid_query", "limit must be an integer.") from None
    if not 1 <= limit <= 500:
        raise ApiError(400, "invalid_query", "limit must be between 1 and 500.")

    def find(store: Any) -> list[Any]:
        return store.list_series(
            provider=_query(req, "provider"),
            area=_query(req, "country"),
            query=_query(req, "query"),
        )

    found = await _macro_call(req, find)
    return {
        "series": [_meta_dict(m) for m in found[:limit]],
        "total": len(found),
        "truncated": len(found) > limit,
    }


def _macro_view(req: Request, store: Any) -> tuple[Any, Any, list[Any]]:
    """``(meta, as_of, rows)`` of the requested series view: look-ahead unless ``as_of``."""
    from vietquant.cli.macro import _instant

    series, at = req.params["id"], _instant(_query(req, "as_of"))
    start, end, strict = _query(req, "start"), _query(req, "end"), req.flag("strict")
    meta = store.meta(series)
    if at is None:
        rows = store.latest(series, start=start, end=end, strict=strict)
    else:
        rows = store.asof(series, at, start=start, end=end, strict=strict)
    return meta, at, rows


def _stamp(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def _binary(body: bytes | str, content_type: str) -> Response:
    data = body.encode("utf-8") if isinstance(body, str) else body
    return Response(200, data, content_type, {"Cache-Control": "no-store"})


async def _macro_series(req: Request) -> dict | Response:
    from vietquant.cli.macro import _meta_dict

    fmt = (_query(req, "format") or "json").lower()
    if fmt not in ("json", "csv"):
        raise ApiError(400, "invalid_query", "format must be json or csv.")

    def read(store: Any) -> dict[str, Any] | str:
        meta, at, rows = _macro_view(req, store)
        if fmt == "csv":
            import csv
            import io

            out = io.StringIO()
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(
                ["series_id", "period", "period_end", "value", "available_at", "pit", "revision"]
            )
            for r in rows:
                writer.writerow(
                    [meta.id, r.period, r.period_end.isoformat(), str(r.value),
                     _stamp(r.available_at), r.pit, r.revision]
                )  # fmt: skip
            return out.getvalue()
        return {
            "series": _meta_dict(meta),
            "view": "latest" if at is None else "as_of",
            "as_of": None if at is None else _stamp(at),
            "look_ahead": at is None,
            "points": [
                {
                    "period": r.period,
                    "period_end": r.period_end.isoformat(),
                    "value": str(r.value),
                    "available_at": _stamp(r.available_at),
                    "pit": r.pit,
                    "revision": r.revision,
                }
                for r in rows
            ],
        }

    result = await _macro_call(req, read)
    return _binary(result, "text/csv; charset=utf-8") if isinstance(result, str) else result


def _macro_chart(png: bool) -> Handler:
    async def handler(req: Request) -> Response:
        from vietquant.cli.macro import _meta_dict

        try:
            scale = float(_query(req, "scale") or "2")
        except ValueError:
            raise ApiError(400, "invalid_query", "scale must be a number.") from None
        if not 0.25 <= scale <= 4:
            raise ApiError(400, "invalid_query", "scale must be between 0.25 and 4.")

        def read(store: Any) -> tuple[dict[str, Any], list[tuple[str, float]]]:
            meta, at, rows = _macro_view(req, store)
            return _meta_dict(meta), [(r.period_end.isoformat(), float(r.value)) for r in rows]

        meta, points = await _macro_call(req, read)
        if not points:
            raise ApiError(404, "no_data", "The series has no observations in this view.")
        svg = _macro_chart_svg(meta, points)
        if not png:
            return _binary(svg, "image/svg+xml")
        try:
            from vietquant.viz.raster import svg_to_png
        except ModuleNotFoundError:
            raise ApiError(501, "not_available", "PNG rendering is not available.") from None
        return _binary(await asyncio.to_thread(svg_to_png, svg, scale=scale), "image/png")

    return handler


def _macro_chart_svg(meta: dict[str, Any], points: list[tuple[str, float]]) -> str:
    try:
        from vietquant.viz.agent_charts import macro_chart
    except ModuleNotFoundError:
        from vietquant.viz.svg import line_chart

        title = f"{meta['id']}  {meta['title']}"
        chart = line_chart(
            [v for _, v in points],
            [datetime.fromisoformat(d) for d, _ in points],
            title=title,
            y_label=str(meta.get("unit") or ""),
        )
        return chart.svg
    return macro_chart(meta, points).chart.svg


async def _openapi(req: Request) -> dict[str, Any]:
    return build_openapi(req.server.routes, req.server.hub.topics())


_OBJ = {"type": "object", "additionalProperties": True}
_FLAGS = ("async", "html", "strict")  # boolean query parameters (0 or 1)
_CONFIG_NOTE = " Config: see docs/configuration.md; data is limited to synthetic or workspace csv."


def register_builtin_routes(table: RouteTable) -> None:
    """The routes every server has; extensions are added after these."""
    add = table.add
    add("GET", "/health", _health, public=True, summary="Liveness probe", tags=("meta",))
    add(
        "GET",
        "/openapi.json",
        _openapi,
        public=True,
        summary="OpenAPI 3.1 document",
        tags=("meta",),
    )
    add("GET", "/version", _version_handler, summary="Package and API version", tags=("meta",))
    add("GET", "/markets", _markets, summary="List market profiles", tags=("reference",))
    add("GET", "/markets/{id}", _market, summary="Describe one market profile", tags=("reference",))
    add("GET", "/providers", _providers, summary="List data/broker providers", tags=("reference",))
    add("GET", "/strategies", _strategies, summary="List strategies", tags=("reference",))
    run_query = (
        ("async", "1 returns 202 and a job to poll or follow on /ws instead of waiting"),
        ("html", "1 adds a self-contained HTML dashboard to the result"),
    )
    for path, handler, label in (
        ("/backtest", _backtest, "Run a backtest from a lab config"),
        ("/regime-study", _regime_study, "Run a regime study from a config"),
        ("/rl-experiment", _rl_experiment, "Run an RL experiment from a config"),
    ):
        add(
            "POST", path, handler, role="trader", summary=label + ". " + _MAX_ASYNC_NOTE,
            tags=("research",), request={**_OBJ, "description": label + "." + _CONFIG_NOTE},
            response={"$ref": "#/components/schemas/RunResult"}, query=run_query,
        )  # fmt: skip
    add("GET", "/jobs", _jobs, summary="List your jobs", tags=("jobs",))
    add("GET", "/jobs/{id}", _job, summary="One job with its result", tags=("jobs",))
    add(
        "GET", "/experiments", _experiments, summary="List logged runs (needs --experiments-dir)",
        tags=("experiments",),
        query=(
            ("kind", "backtest, regime, rl, ml or custom"), ("status", "run status"),
            ("name", "case-insensitive substring"), ("tag", "repeatable; all must be present"),
            ("limit", "1-500, default 100"),
        ),
    )  # fmt: skip
    add("GET", "/experiments/{id}", _experiment, summary="One logged run", tags=("experiments",))
    add("GET", "/macro/providers", _macro_providers, summary="List macro data providers",
        tags=("macro",))  # fmt: skip
    add("GET", "/macro/concepts", _macro_concepts, summary="Canonical macro concepts and baskets",
        tags=("macro",))  # fmt: skip
    add(
        "GET", "/macro/regions", _macro_regions, tags=("macro",),
        summary="Region groups, or the members of one group on a date",
        query=(("group", "group name (omit to list groups)"), ("on", "date YYYY-MM-DD")),
    )  # fmt: skip
    add(
        "GET", "/macro/series", _macro_search, tags=("macro",),
        summary="Search the series in the macro store (needs --macro-store)",
        query=(
            ("query", "case-insensitive substring of the id or title"),
            ("provider", "exact provider name"), ("country", "exact area code, e.g. VNM"),
            ("limit", "1-500, default 50"),
        ),
    )  # fmt: skip
    add(
        "GET", "/macro/series/{id}", _macro_series, tags=("macro",),
        summary="One stored series, point in time (needs --macro-store)",
        query=(
            *_MACRO_VIEW, ("strict", "1 ignores estimated release dates"),
            ("format", "json (default) or csv"),
        ),
        media={
            "application/json": {"type": "object", "additionalProperties": True},
            "text/csv": {"type": "string"},
        },
    )  # fmt: skip
    for ext, mime in (("png", "image/png"), ("svg", "image/svg+xml")):
        add(
            "GET", f"/macro/series/{{id}}/chart.{ext}", _macro_chart(ext == "png"), tags=("macro",),
            summary=f"{ext.upper()} line chart of one stored series (needs --macro-store)",
            query=(
                *_MACRO_VIEW, ("strict", "1 ignores estimated release dates"),
                *((("scale", "PNG pixel scale 0.25-4, default 2"),) if ext == "png" else ()),
            ),
            media={mime: _BINARY if ext == "png" else {"type": "string"}},
        )  # fmt: skip
    from vietquant.server.research import register_research_routes

    register_research_routes(table)


# ------------------------------------------------------------------------------ OpenAPI


def build_openapi(table: RouteTable, topics: list[str]) -> dict[str, Any]:
    """The OpenAPI 3.1 document, generated from the route table so it cannot drift."""
    paths: dict[str, dict[str, Any]] = {}
    for route in table:
        operation: dict[str, Any] = {
            "summary": route.summary,
            "tags": list(route.tags),
            "operationId": _operation_id(route),
            "x-vietquant-role": route.role,
            "parameters": [
                {"name": name, "in": "path", "required": True, "schema": {"type": "string"}}
                for name in route.parameters
            ]
            + [
                {
                    "name": name,
                    "in": "query",
                    "required": False,
                    "description": text,
                    "schema": {
                        "type": "string",
                        **({"enum": ["0", "1"]} if name in _FLAGS else {}),
                    },
                }
                for name, text in route.query
            ],  # fmt: skip
            "responses": {
                str(route.status): {
                    "description": "Success",
                    "content": {
                        mime: {"schema": schema}
                        for mime, schema in (
                            route.media or {"application/json": route.response or _OBJ}
                        ).items()
                    },
                },
                "400": _error("Invalid request"),
                "404": _error("Not found"),
                **(
                    {"409": _error("Macro store not configured")}
                    if route.path.startswith("/macro/series")
                    else {}
                ),
                "429": _error("Rate limited or too many jobs"),
            },
        }
        if route.request is not None:
            operation["requestBody"] = {
                "required": True,
                "content": {"application/json": {"schema": route.request}},
            }
            operation["responses"]["413"] = _error("Body too large")
        if route.query and any(name == "async" for name, _ in route.query):
            operation["responses"]["202"] = {
                "description": "Job accepted",
                "content": {
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "properties": {"job": {"$ref": "#/components/schemas/Job"}},
                        }
                    }
                },
            }
        if not route.public:
            operation["security"] = [{"bearerAuth": []}]
            operation["responses"]["401"] = _error("Missing or invalid token")
            operation["responses"]["403"] = _error("Role not allowed")
        else:
            operation["security"] = []
        paths.setdefault(route.path, {})[route.method.lower()] = operation
    paths["/ws"] = {
        "get": {
            "summary": "WebSocket upgrade (RFC 6455); see x-vietquant-websocket",
            "tags": ["stream"],
            "operationId": "websocket",
            "security": [{"bearerAuth": []}],
            "x-vietquant-role": "read",
            "responses": {
                "101": {"description": "Switching protocols"},
                "401": _error("Missing or invalid token"),
            },
            "x-vietquant-websocket": {
                "client": {
                    "subscribe": {"op": "subscribe", "topics": ["jobs", "jobs:<job id>"]},
                    "unsubscribe": {"op": "unsubscribe", "topics": ["jobs"]},
                    "ping": {"op": "ping"},
                },
                "server": {
                    "event": {"topic": "jobs", "event": "<runtime.events JSON dict>"},
                    "result": {"topic": "jobs:<id>", "event": "...", "result": "<run result>"},
                },
                "topics": topics,
            },
        }
    }
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "VietQuant API",
            "version": _version(),
            "description": "Research and live-runtime API. JSON everywhere; bearer-token auth.",
        },
        "tags": [{"name": n} for n in sorted({t for r in table for t in r.tags} | {"stream"})],
        "paths": dict(sorted(paths.items())),
        "components": {
            "securitySchemes": {"bearerAuth": {"type": "http", "scheme": "bearer"}},
            "schemas": {
                "Error": {
                    "type": "object",
                    "required": ["error"],
                    "properties": {
                        "error": {
                            "type": "object",
                            "required": ["code", "message"],
                            "properties": {
                                "code": {"type": "string"},
                                "message": {"type": "string"},
                            },
                        }
                    },
                },
                "Job": {
                    "type": "object",
                    "required": ["id", "kind", "state"],
                    "properties": {
                        "id": {"type": "string"},
                        "kind": {"type": "string"},
                        "state": {"enum": ["queued", "running", "done", "failed"]},
                        "created": {"type": "string", "format": "date-time"},
                        "error": {"type": ["object", "null"]},
                        "result": {"type": ["object", "null"]},
                    },
                },
                "RunResult": {
                    "type": "object",
                    "required": ["summary"],
                    "properties": {
                        "job": {"type": "string"},
                        "summary": _OBJ,
                        "html": {"type": "string"},
                    },
                },
                "ResearchResult": {
                    "type": "object",
                    "required": ["result", "evidence"],
                    "properties": {
                        "job": {"type": "string"},
                        "result": _OBJ,
                        "evidence": {
                            "type": "object",
                            "required": ["endpoint", "config_hash"],
                            "properties": {
                                "endpoint": {"type": "string"},
                                "config_hash": {"type": "string"},
                                "data_hash": {"type": ["string", "null"]},
                                "limits": _OBJ,
                                "study": {"type": ["object", "null"]},
                            },
                        },
                    },
                },
            },
        },
    }


def _error(description: str) -> dict[str, Any]:
    return {
        "description": description,
        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}},
    }


def _operation_id(route: Route) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", route.path.lower()).strip("_") or "root"
    return f"{route.method.lower()}_{slug}"
