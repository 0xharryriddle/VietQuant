"""Local desktop-style web app: static shell, JSON API and an SSE live stream.

Security model (the server runs on the user's machine, next to files and credentials):

* binds ``127.0.0.1``/``localhost`` only and refuses any request whose ``Host`` is not loopback
  (DNS-rebinding guard) or whose ``Origin`` differs from ``Host`` (cross-site fetches);
* every ``POST`` needs ``Content-Type`` JSON (CSV for uploads) *and* ``X-VietQuant: 1``, which a
  cross-origin page cannot send without a CORS preflight this server never approves;
* bodies are length-limited, static files come from a fixed allowlist, CSV paths in configs are
  resolved inside the workspace only, and error responses never carry tracebacks.

``GET /live`` serves the standalone live order-book page, fed by the ``/api/live`` stream; ``live=``
pins that stream to one book and speed (what ``vietquant lab live`` does).
"""

from __future__ import annotations

import copy
import csv
import functools
import hashlib
import io
import json
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import fields, replace
from datetime import UTC
from decimal import Decimal
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

from vietquant import lab
from vietquant.app import endpoints
from vietquant.app.errors import ApiError
from vietquant.app.worlddata import CsvFile, WorldData
from vietquant.core.domain import from_ns
from vietquant.core.net import BIND_HOSTS, is_loopback_host_header
from vietquant.data.bars import MarketData, load_bars_csv
from vietquant.data.inspect import inspect_bars
from vietquant.data.io import untrusted_sql
from vietquant.experiments import file_sha256
from vietquant.lab.config import DEFAULT_INITIAL_CASH
from vietquant.market.spec import BookSpec, book_spec
from vietquant.markets import list_markets
from vietquant.regimes.study import DEMO_REGIME_STUDY, run_regime_study
from vietquant.rl.agents import agent_names
from vietquant.rl.experiment import (
    DEMO_RL_EXPERIMENT,
    available_baselines,
    default_baselines,
    run_rl_experiment,
)
from vietquant.rl.registry import list_envs
from vietquant.viz import render_dashboard, render_live_page, validate_payload
from vietquant.viz.dashboard import PAGE_LANGUAGES
from vietquant.viz.provenance import attach_data_provenance
from vietquant.viz.svg import tearsheet

__all__ = ["ApiError", "AppServer"]

log = logging.getLogger("vietquant.app")

MAX_JSON_BYTES = 1 << 20
MAX_CSV_BYTES = 20 << 20
MAX_DRAIN_BYTES = 32 << 20
MAX_HEAVY_JOBS = 2
MAX_LIVE_STREAMS = 4
MAX_LIVE_SPEED = 1000.0
MAX_BOOK_DURATION_S = 600
MAX_MM_EPISODES = 20
MAX_MM_EPISODE_S = 300.0
MAX_RL_TRAIN_EPISODES = 3_000
MAX_RL_EVAL_EPISODES = 100
MAX_RL_VALID_EPISODES = 20
MAX_RL_BOOT = 5_000
MAX_RL_STEPS = 1_000
MAX_RL_PERIODS = 5_000
MAX_RL_SYMBOLS = 8
MAX_RL_WORK = 1_000_000
PREVIEW_ROWS = 20
_CACHE_ENTRIES = 6

_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
# Standalone exports are downloads (``attachment``); this policy only matters if one is opened.
_EXPORT_CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'"
# The standalone live page is inline like an export but opens one same-origin EventSource.
_LIVE_PAGE_CSP = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"
)
_NAME_RE = re.compile(r"[A-Za-z0-9._-]+\.csv")
_STATIC: dict[str, tuple[str, str, str]] = {
    "index.html": ("vietquant.app", "static", "text/html; charset=utf-8"),
    "app.js": ("vietquant.app", "static", "text/javascript; charset=utf-8"),
    "app.css": ("vietquant.app", "static", "text/css; charset=utf-8"),
    "i18n.js": ("vietquant.app", "static", "text/javascript; charset=utf-8"),
    "dashboard.js": ("vietquant.viz", "assets", "text/javascript; charset=utf-8"),
    "dashboard.css": ("vietquant.viz", "assets", "text/css; charset=utf-8"),
}
_AGENT_DEFAULTS = {
    "gamma": 0.1,
    "horizon_s": 60.0,
    "order_size": 5.0,
    "max_inventory": 50.0,
    "refresh_s": 0.5,
}
_SLIPPAGE_MODELS = [
    {"name": "none", "params": {}},
    {"name": "fixed_bps", "params": {"bps": "2"}},
    {"name": "sqrt_impact", "params": {"coefficient": "0.1"}},
    {"name": "fixed_spread", "params": {"spread": "0", "spread_bps": "10"}},
    {"name": "volume_share", "params": {"volume_limit": "0.025", "price_impact": "0.1"}},
    {
        "name": "almgren_chriss",
        "params": {
            "gamma": "0.314",
            "eta": "0.142",
            "alpha": "1",
            "beta": "0.6",
            "delta": "0.25",
            "impact_time": "1",
            "permanent_fraction": "0.5",
            "noise_bps": "0",
            "shares_out": None,
            "sigma": None,
            "seed": 0,
        },
    },
    {"name": "transient", "params": {"kappa": "0.1", "resilience": "0"}},
]
_SWEEP_METRICS = ["sharpe", "sortino", "cagr", "calmar", "total_return"]

_ERR_RUN = "The run failed. Check the configuration and try again."


@cache
def _static_bytes(name: str) -> bytes:
    package, folder, _ = _STATIC[name]
    return files(package).joinpath(folder, name).read_bytes()


def _json_default(value: object) -> object:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _finite(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _dumps(value: Any) -> bytes:
    """Compact JSON; non-finite floats become ``null`` (the dashboard treats them as gaps)."""
    try:
        text = json.dumps(value, separators=(",", ":"), allow_nan=False, default=_json_default)
    except ValueError:
        text = json.dumps(
            _finite(value), separators=(",", ":"), allow_nan=False, default=_json_default
        )
    return text.encode("utf-8")


def _valid_name(name: str) -> bool:
    return (
        len(name) <= 100
        and _NAME_RE.fullmatch(name) is not None
        and not name.startswith(".")
        and ".." not in name
    )


def _iso(ns: int) -> str:
    return from_ns(ns).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _version() -> str:
    try:
        return metadata.version("vietquant")
    except metadata.PackageNotFoundError:
        return "dev"


def _rl_number(node: object, key: str, default: float) -> float:
    value = node.get(key, default) if isinstance(node, dict) else default
    return (
        float(value) if isinstance(value, int | float) and not isinstance(value, bool) else default
    )


def _rl_cap(node: object, key: str, limit: float, where: str) -> None:
    value = node.get(key) if isinstance(node, dict) else None
    if isinstance(value, int | float) and not isinstance(value, bool) and value > limit:
        raise ApiError(
            400, "invalid_config", f"{where}.{key} must be at most {limit:g} in the app."
        )


def _dict_at(source: dict[str, Any], key: str) -> dict[str, Any]:
    value = source.get(key)
    return value if isinstance(value, dict) else {}


def _at(source: object, *keys: str) -> object:
    """``source[k1][k2]...``, or ``None`` where a level is missing or not an object."""
    for key in keys:
        if not isinstance(source, dict):
            return None
        source = source.get(key)
    return source


def _check_rl_limits(config: object) -> None:
    """Bound the work one RL request may do; shape errors are left to the experiment parser."""
    if not isinstance(config, dict):
        return
    env = _dict_at(config, "env")
    env_id = env.get("id")
    env_cfg = _dict_at(env, "config")
    train = _dict_at(config, "train")
    evaluate = _dict_at(config, "evaluate")
    agent = _dict_at(config, "agent")
    params = _dict_at(agent, "params")
    data = env_cfg.get("data")
    if isinstance(data, dict):
        if set(data) - {"synthetic", "csv"}:
            raise ApiError(
                400, "invalid_config", "The app supports synthetic or workspace CSV data only."
            )
        synthetic = data.get("synthetic")
        _rl_cap(synthetic, "periods", MAX_RL_PERIODS, "env.config.data.synthetic")
        if isinstance(synthetic, dict) and isinstance(synthetic.get("symbols"), list):
            if len(synthetic["symbols"]) > MAX_RL_SYMBOLS:
                raise ApiError(
                    400, "invalid_config", f"At most {MAX_RL_SYMBOLS} symbols in the app."
                )
    _rl_cap(train, "episodes", MAX_RL_TRAIN_EPISODES, "train")
    _rl_cap(train, "eval_episodes", MAX_RL_VALID_EPISODES, "train")
    _rl_cap(evaluate, "episodes", MAX_RL_EVAL_EPISODES, "evaluate")
    _rl_cap(evaluate, "n_boot", MAX_RL_BOOT, "evaluate")
    _rl_cap(params, "degree", 2, "agent.params")
    _rl_cap(params, "population", 64, "agent.params")
    _rl_cap(params, "rollouts_per_candidate", 5, "agent.params")
    _rl_cap(params, "bins", 20, "agent.params")
    wrappers: Any = config.get("wrappers")
    if not isinstance(wrappers, list):
        wrappers = []
    for i, wrapper in enumerate(wrappers):
        _rl_cap(wrapper, "k", 8, f"wrappers[{i}]")
        _rl_cap(wrapper, "episodes", 20, f"wrappers[{i}]")
    if env_id == "vietquant/Execution-v0":
        horizon, interval = (
            _rl_number(env_cfg, "horizon_s", 20.0),
            _rl_number(env_cfg, "decision_ms", 1000.0),
        )
    elif env_id == "vietquant/MarketMaking-v0":
        horizon, interval = (
            _rl_number(env_cfg, "episode_s", 60.0),
            _rl_number(env_cfg, "decision_ms", 500.0),
        )
    else:
        horizon, interval = _rl_number(env_cfg, "episode_length", 0.0), 1.0
    book = env_id in ("vietquant/Execution-v0", "vietquant/MarketMaking-v0")
    steps = horizon * 1000.0 / interval if book and interval >= 1 else horizon
    if steps > MAX_RL_STEPS:
        raise ApiError(
            400, "invalid_config", f"Episodes may have at most {MAX_RL_STEPS} steps in the app."
        )
    episodes = _rl_number(train, "episodes", 100.0)
    every = _rl_number(train, "eval_every", max(1.0, episodes // 10))
    validations = (episodes // every + 1 if every >= 1 else 0) * _rl_number(
        train, "eval_episodes", 5.0
    )
    baselines = evaluate.get("baselines")
    count = len(baselines) if isinstance(baselines, list) else 4
    test_episodes = 2.0 * (1 + count) * _rl_number(evaluate, "episodes", 20.0)
    warmup = _rl_number(
        next((w for w in wrappers if isinstance(w, dict) and w.get("name") == "normalize"), {}),
        "episodes",
        5.0,
    )
    work = steps * (10.0 if book else 1.0) * (episodes + validations + test_episodes + warmup)
    if work > MAX_RL_WORK:
        raise ApiError(
            400,
            "invalid_config",
            f"This experiment is too large for the app (about {work:,.0f} weighted simulated "
            f"steps; limit {MAX_RL_WORK:,}). Lower the training episodes, episode length or "
            "evaluation episodes, or run it with `vietquant rl run`.",
        )


def _macro_path(explicit: Path | None, has_workspace: bool, workspace: Path) -> Path:
    """The macro store: ``macro_store`` if given, else ``$VIETQUANT_MACRO`` (shared with the
    ``vietquant macro`` commands), else ``vietquant-macro.sqlite`` in an explicit workspace, else
    the CLI default ``~/.vietquant/macro.sqlite``."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("VIETQUANT_MACRO")
    if env:
        return Path(env).expanduser().resolve()
    if has_workspace:
        return workspace / "vietquant-macro.sqlite"
    return Path.home() / ".vietquant" / "macro.sqlite"


class AppServer:
    """The ``vietquant app`` server. ``workspace`` holds uploaded/local CSV bars.

    ``live`` pins the ``/api/live`` stream to one ``(book spec, speed)`` and ignores the query;
    ``max_frames`` bounds the frames each stream sends (a test hook).
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8700,
        workspace: Path | None = None,
        macro_store: Path | None = None,
        live: tuple[BookSpec, float] | None = None,
        max_frames: int | None = None,
    ) -> None:
        if host not in BIND_HOSTS:
            raise ValueError("the app server binds loopback addresses only")
        if live is not None and not 0 < live[1] <= MAX_LIVE_SPEED:
            raise ValueError(f"speed must be in (0, {MAX_LIVE_SPEED:g}]")
        self._live_pin = live
        self.max_frames = max_frames
        root = Path(workspace) if workspace is not None else Path.home() / ".vietquant/workspace"
        root.mkdir(parents=True, exist_ok=True)
        self.workspace = root.resolve()
        self._heavy = threading.BoundedSemaphore(MAX_HEAVY_JOBS)
        self._streams = threading.BoundedSemaphore(MAX_LIVE_STREAMS)
        self._closing = threading.Event()
        self.studies_path = self.workspace / "vietquant-studies.db"
        self.macro_path = _macro_path(macro_store, workspace is not None, self.workspace)
        self.world = WorldData(self, self.macro_path)
        self._write_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._runs: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._stats: dict[tuple[str, str], dict[str, Any]] = {}
        self._serving = False
        self._thread: threading.Thread | None = None
        self._httpd = ThreadingHTTPServer((host, port), _handler_for(self))
        self._httpd.daemon_threads = True

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/"

    def start(self) -> AppServer:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._serving = True
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._serving = True
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self._serving = False

    def shutdown(self) -> None:
        self._closing.set()
        if self._serving:
            self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # ------------------------------------------------------------------ run helpers

    def run_heavy(self, job: Callable[[], Any]) -> Any:
        """Run CPU-bound work on the handler thread, at most ``MAX_HEAVY_JOBS`` at a time."""
        if not self._heavy.acquire(blocking=False):
            raise ApiError(429, "busy", "Too many simulations are running; try again shortly.")
        try:
            with untrusted_sql():
                return job()
        except lab.LabConfigError as exc:
            raise ApiError(400, "invalid_config", str(exc)) from None
        except ApiError:
            raise
        except Exception:
            log.exception("job failed")
            raise ApiError(500, "run_failed", _ERR_RUN) from None
        finally:
            self._heavy.release()

    def cached(self, kind: str, config: object, build: Callable[[], dict[str, Any]]) -> dict:
        """Deterministic runs are memoised so exports do not recompute the simulation.  The key
        holds the SHA-256 of every workspace file the request names, so a file replaced or
        edited since the last run (even one of the same size and time) is read again.  A run
        whose files changed while it read them is not kept."""
        files = self._named_files(config)
        key = hashlib.sha256(
            json.dumps([kind, config, files], sort_keys=True, default=str).encode()
        ).hexdigest()
        with self._cache_lock:
            hit = self._runs.get(key)
            if hit is not None:
                self._runs.move_to_end(key)
                return hit
        value = build()
        if self._named_files(config) == files:
            with self._cache_lock:
                self._runs[key] = value
                while len(self._runs) > _CACHE_ENTRIES:
                    self._runs.popitem(last=False)
        return value

    def _named_files(self, node: object) -> dict[str, str]:
        """``{name: sha256}`` of every string in a request that names a workspace file.

        Every file a request may read is a workspace file named by a plain string somewhere in
        it (``data.csv``, ``execution.detail.bars``, ``*_file``, a tape's ``data.file``, ...);
        a string that only happens to equal a file name costs a hash, never a wrong hit."""
        found: dict[str, str] = {}
        stack = [node]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, str) and item not in found:
                try:
                    found[item] = file_sha256(self.contain(item, "file"))
                except (lab.LabConfigError, OSError):  # not a file (or a name too long to be one)
                    continue
        return found

    def resolve_csv(self, config: object) -> None:
        """Reject ``data.csv`` values that are absolute, traversing, or missing in the workspace."""
        data = config.get("data") if isinstance(config, dict) else None
        if not isinstance(data, dict) or "csv" not in data:
            return
        name = data["csv"]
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
            raise lab.LabConfigError("data.csv must be a relative path inside the workspace")
        target = (self.workspace / name).resolve()
        if not target.is_relative_to(self.workspace):
            raise lab.LabConfigError("data.csv must be a relative path inside the workspace")
        if not target.is_file():
            raise lab.LabConfigError("data.csv was not found in the workspace")

    def contain(self, value: object, where: str, *, allow_absolute: bool = False) -> str:
        """Resolve a config path inside the workspace (``LabConfigError`` otherwise)."""
        return lab.contain_workspace_file(
            value, where, workspace=self.workspace, allow_absolute=allow_absolute
        )

    def guard_config(self, config: Any) -> Any:
        """Sanitised copy of a client config: ``study``, ``macro`` and stores are refused and
        every file (``data``, ``execution.detail.bars``, ``*_file`` and path keys anywhere,
        nested strategies included) must be a workspace file, rewritten to its resolved path."""
        return lab.guard_untrusted_config(config, self.contain)

    def search_guard(self) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """The per-trial spec guard of a search (picklable for process engines)."""
        return functools.partial(
            lab.guard_untrusted_config,
            contain=functools.partial(
                lab.contain_workspace_file, workspace=self.workspace, allow_absolute=True
            ),
        )

    # ------------------------------------------------------------------ data files

    def csv_stats(self, path: Path) -> dict[str, Any]:
        key = (path.name, file_sha256(path))
        with self._cache_lock:
            hit = self._stats.get(key)
        if hit is not None:
            return hit
        info: dict[str, Any] = {"name": path.name, "size": path.stat().st_size}
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                bars = load_bars_csv(stream)
            info.update(_describe(bars))
        except (ValueError, UnicodeDecodeError) as exc:
            info["error"] = str(exc) if isinstance(exc, ValueError) else "file is not UTF-8"
        if file_sha256(path) == key[1]:  # not replaced while it was read
            with self._cache_lock:
                self._stats = {k: v for k, v in self._stats.items() if k[0] != path.name}
                self._stats[key] = info
        return info

    def list_data(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted(self.workspace.glob("*.csv")):
            if path.is_file() and _valid_name(path.name):
                out.append(self.csv_stats(path))
        return out

    def preview(self, name: str) -> dict[str, Any]:
        if not _valid_name(name):
            raise ApiError(400, "invalid_name", "File name must match [A-Za-z0-9._-]+.csv.")
        path = self.workspace / name
        if not path.is_file():
            raise ApiError(404, "not_found", "No such data file.")
        info = dict(self.csv_stats(path))
        rows: list[list[str]] = []
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            for row in reader:
                if len(rows) >= PREVIEW_ROWS:
                    break
                rows.append(row)
        info.update(header=header, preview=rows)
        return info

    def inspect(self, name: str, options: object) -> dict[str, Any]:
        """Data-quality report and dataset dashboard payload for one workspace CSV.

        ``market`` (a market id) dates daily bars on that venue's calendar, as ``vietquant data
        inspect --market`` does; without it a gap is a missing UTC weekday."""
        if not _valid_name(name):
            raise ApiError(400, "invalid_name", "File name must match [A-Za-z0-9._-]+.csv.")
        if not isinstance(options, dict) or set(options) - {"frequency", "market"}:
            raise ApiError(400, "invalid_config", "Expected {} or {frequency, market}.")
        frequency = options.get("frequency")
        if frequency is not None and (
            not isinstance(frequency, str) or not 1 <= len(frequency) <= 16
        ):
            raise ApiError(400, "invalid_config", "frequency must be a short string such as 1d.")
        market = options.get("market")
        if market is not None and market not in list_markets():
            raise ApiError(
                400,
                "invalid_config",
                f"Unknown market {market!r}. Choose one of: {', '.join(list_markets())}.",
            )
        path = self.workspace / name
        if not path.is_file():
            raise ApiError(404, "not_found", "No such data file.")

        def build() -> dict[str, Any]:
            try:
                with path.open("r", encoding="utf-8-sig", newline="") as stream:
                    data = MarketData.from_bars(load_bars_csv(stream))
                report = inspect_bars(data, frequency=frequency, market=market)
            except (ValueError, UnicodeDecodeError) as exc:
                raise ApiError(
                    400, "invalid_data", f"The file could not be inspected: {exc}"
                ) from None
            payload = lab.dataset_payload(report, data, title=f"Data quality \u00b7 {name}")
            if market is not None:
                payload["subtitle"] += f" \u00b7 {market} calendar"
            attach_data_provenance(payload, {"csv": name})
            return {"summary": report.to_dict()["summary"], "payload": payload}

        key = {"name": name, "frequency": frequency, "market": market}  # the file is hashed
        return self.cached("inspect", key, lambda: self.run_heavy(build))

    def save_csv(self, name: str, body: bytes, replace: bool) -> dict[str, Any]:
        if not _valid_name(name):
            raise ApiError(400, "invalid_name", "File name must match [A-Za-z0-9._-]+.csv.")
        try:
            text = body.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ApiError(400, "invalid_csv", "CSV must be UTF-8 text.") from None

        def validate() -> list:
            try:
                return load_bars_csv(io.StringIO(text, newline=""))
            except ValueError as exc:
                raise ApiError(400, "invalid_csv", str(exc)) from None

        bars = self.run_heavy(validate)
        if not bars:
            raise ApiError(400, "invalid_csv", "CSV contains no bars.")
        target = self.workspace / name
        with self._write_lock:
            if target.exists() and not replace:
                raise ApiError(409, "exists", "A file with that name exists; use replace=1.")
            tmp = self.workspace / f".upload-{os.getpid()}-{threading.get_ident()}.tmp"
            try:
                tmp.write_bytes(body)
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        return {**self.csv_stats(target)}

    # ------------------------------------------------------------------ catalog

    def catalog(self) -> dict[str, Any]:
        from vietquant.market.flow import FlowParams

        flow = {f.name: f.default for f in fields(FlowParams)}
        return {
            "version": _version(),
            "strategies": lab.strategy_catalog(),
            "slippage_models": _SLIPPAGE_MODELS,
            "plugins": _plugin_names(),
            "sweep_metrics": _SWEEP_METRICS,
            "markets": list_markets(),
            # what the backend uses when a backtest config leaves a field out
            "defaults": {"account": {"initial_cash": DEFAULT_INITIAL_CASH}},
            "demos": {
                "backtests": lab.DEMO_BACKTESTS,
                "book": lab.DEMO_BOOK,
                "regime": DEMO_REGIME_STUDY,
                "rl": DEMO_RL_EXPERIMENT,
            },
            "rl": {
                # pure Python and plugged-in agents; the deep ones run from the CLI
                "agents": [name for name in agent_names() if ":" not in name],
                "envs": [
                    {
                        "id": env_id,
                        "summary": summary,
                        "baselines": list(available_baselines(env_id)),
                        "default_baselines": default_baselines(env_id),
                    }
                    for env_id, summary in list_envs().items()
                ],
            },
            **endpoints.catalog_extras(),
            "flow_defaults": flow,
            "agent_defaults": _AGENT_DEFAULTS,
            "limits": {
                "json_bytes": MAX_JSON_BYTES,
                "csv_bytes": MAX_CSV_BYTES,
                "book_max_duration_s": MAX_BOOK_DURATION_S,
                "live_max_speed": MAX_LIVE_SPEED,
                "mm_max_episodes": MAX_MM_EPISODES,
                "mm_max_episode_s": MAX_MM_EPISODE_S,
                "rl_max_train_episodes": MAX_RL_TRAIN_EPISODES,
                "rl_max_eval_episodes": MAX_RL_EVAL_EPISODES,
                "rl_max_work_steps": MAX_RL_WORK,
                **endpoints.limits(),
            },
            "workspace": str(self.workspace),
        }

    # ------------------------------------------------------------------ simulations

    def backtest(self, config: object) -> dict[str, Any]:
        def build() -> dict[str, Any]:
            safe = self.guard_config(config)
            run = lab.run_backtest_config(safe, base_dir=self.workspace)
            attach_data_provenance(run.payload, _at(safe, "data"))
            return {"summary": run.summary, "payload": run.payload}

        return self.cached("backtest", config, lambda: self.run_heavy(build))

    def regime_study(self, config: object) -> dict[str, Any]:
        def build() -> dict[str, Any]:
            safe = self.guard_config(config)
            study = run_regime_study(safe, base_dir=self.workspace)
            attach_data_provenance(study.payload, _at(safe, "data"))
            return {"summary": study.summary, "payload": study.payload}

        return self.cached("regime-study", config, lambda: self.run_heavy(build))

    def rl_experiment(self, config: object) -> dict[str, Any]:
        _check_rl_limits(config)

        def build() -> dict[str, Any]:
            safe = self.guard_config(config)
            experiment = run_rl_experiment(safe, base_dir=self.workspace)
            attach_data_provenance(experiment.payload, _at(safe, "env", "config", "data"))
            return {"summary": experiment.summary, "payload": experiment.payload}

        return self.cached("rl-experiment", config, lambda: self.run_heavy(build))

    def book(self, config: object) -> dict[str, Any]:
        def build() -> dict[str, Any]:
            spec = book_spec(config, max_duration_s=MAX_BOOK_DURATION_S)
            payload = lab.book_payload(spec, lab.run_book(spec))
            # the order flow is simulated; the spec holds the seed the run used
            attach_data_provenance(payload, {"source": "synthetic", "seed": spec.seed})
            return {"payload": payload}

        return self.cached("book", config, lambda: self.run_heavy(build))

    def mm_eval(self, config: object) -> dict[str, Any]:
        if not isinstance(config, dict) or set(config) - {"episodes", "seed", "episode_s"}:
            raise ApiError(400, "invalid_config", "Expected {episodes, seed, episode_s}.")
        episodes = config.get("episodes", 5)
        seed = config.get("seed", 0)
        episode_s = config.get("episode_s", 60.0)
        if not isinstance(episodes, int) or isinstance(episodes, bool):
            raise ApiError(400, "invalid_config", "episodes must be an integer.")
        if not isinstance(episode_s, int | float) or isinstance(episode_s, bool):
            raise ApiError(400, "invalid_config", "episode_s must be a number.")
        if not 1 <= episodes <= MAX_MM_EPISODES or not 1 <= episode_s <= MAX_MM_EPISODE_S:
            raise ApiError(
                400,
                "invalid_config",
                f"episodes must be 1-{MAX_MM_EPISODES} and episode_s 1-{MAX_MM_EPISODE_S:g}.",
            )

        def build() -> dict[str, Any]:
            policies = lab.evaluate_market_making(
                episodes=episodes, seed=seed, episode_s=float(episode_s)
            )
            return {
                "policies": policies,
                "episodes": episodes,
                "seed": seed,
                "episode_s": float(episode_s),
            }

        return self.cached("mm", config, lambda: self.run_heavy(build))

    def optimize(self, config: object) -> dict[str, Any]:
        return self.cached("optimize", config, lambda: endpoints.optimize_run(self, config))

    def factor_eval(self, config: object) -> dict[str, Any]:
        return self.cached("factor-eval", config, lambda: endpoints.factor_eval(self, config))

    def factor_mine(self, config: object) -> dict[str, Any]:
        return self.cached("factor-mine", config, lambda: endpoints.factor_mine(self, config))

    def portfolio(self, config: object) -> dict[str, Any]:
        return self.cached("portfolio", config, lambda: endpoints.portfolio_run(self, config))

    def hft(self, config: object) -> dict[str, Any]:
        return self.cached("hft", config, lambda: endpoints.hft_run(self, config))

    def live_spec(self, query: dict[str, list[str]]) -> tuple[BookSpec, float]:
        if self._live_pin is not None:
            return self._live_pin

        def number(key: str, default: float, low: float, high: float) -> float:
            raw = query.get(key, [str(default)])[0]
            try:
                value = float(raw)
            except ValueError:
                raise ApiError(400, "invalid_config", f"{key} must be a number.") from None
            if not math.isfinite(value) or not low <= value <= high:
                raise ApiError(400, "invalid_config", f"{key} must be in [{low:g}, {high:g}].")
            return value

        speed = number("speed", 1.0, 0.1, MAX_LIVE_SPEED)
        duration = number("duration", 120.0, 1.0, 3600.0)
        seed = int(number("seed", 42, 0, 2**32 - 1))
        config = copy.deepcopy(lab.DEMO_BOOK)
        config.update(duration_s=duration, seed=seed, title="Live order book")
        if query.get("maker", ["1"])[0] == "0":
            config.pop("agent", None)
        try:
            return book_spec(config), speed
        except lab.LabConfigError as exc:
            raise ApiError(400, "invalid_config", str(exc)) from None


def _plugin_names() -> dict[str, Any]:
    """Registered plugin names per extension point (built-in slippage names excluded)."""
    from vietquant import plugins

    return {
        "data_sources": plugins.data_sources.names(),
        "cost_models": plugins.cost_models.names(),
        "slippage_models": [
            n for n in plugins.slippage_models.names() if n not in plugins.slippage_models.reserved
        ],
        "market_makers": [
            n for n in plugins.market_makers.names() if n not in plugins.market_makers.reserved
        ],
        "describe": plugins.describe_plugins(),
    }


def _describe(bars: list) -> dict[str, Any]:
    if not bars:
        return {"symbols": [], "rows": 0, "start": None, "end": None}
    stamps = [bar.ts_ns for bar in bars]
    return {
        "symbols": sorted({bar.symbol for bar in bars}),
        "rows": len(bars),
        "start": _iso(min(stamps)),
        "end": _iso(max(stamps)),
    }


def _handler_for(app: AppServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "VietQuantApp"
        _export_lang = "en"

        def log_message(self, format: str, *args: object) -> None:
            """Silence per-request logging."""

        # ---- responses
        def _send(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            csp: str = _CSP,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self._security_headers(csp)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _security_headers(self, csp: str = _CSP) -> None:
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", csp)
            self.send_header("Referrer-Policy", "no-referrer")

        def _json(self, value: Any, status: int = 200) -> None:
            self._send(status, _dumps(value), "application/json; charset=utf-8")

        def _fail(
            self,
            status: int,
            code: str,
            message: str,
            field: str | None = None,
            details: dict[str, Any] | None = None,
        ) -> None:
            error: dict[str, Any] = {"code": code, "message": message}
            if field:
                error["field"] = field
            if details:
                error["details"] = details
            self._json({"error": error}, status)

        # ---- request checks
        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            return urlsplit(origin).netloc == (self.headers.get("Host") or "").strip()

        def _read_body(self, content_types: tuple[str, ...], limit: int) -> bytes:
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if self.headers.get("X-VietQuant") != "1" or kind not in content_types:
                raise ApiError(403, "forbidden", "Request rejected.")
            raw = self.headers.get("Content-Length")
            if raw is None or not (raw.isascii() and raw.isdigit()):
                self.close_connection = True
                raise ApiError(411, "length_required", "Content-Length is required.")
            length = int(raw)
            if length > limit:
                self._drain(length)
                self.close_connection = True
                raise ApiError(413, "too_large", f"Request body exceeds {limit >> 10} KiB.")
            return self.rfile.read(length)

        def _drain(self, length: int) -> None:
            """Consume an oversized body so the client can read our 413 instead of a reset."""
            remaining = min(length, MAX_DRAIN_BYTES)
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1 << 16))
                if not chunk:
                    return
                remaining -= len(chunk)

        def _json_body(self) -> object:
            body = self._read_body(("application/json",), MAX_JSON_BYTES)
            try:
                return json.loads(body)
            except (ValueError, UnicodeDecodeError):
                raise ApiError(400, "invalid_json", "Request body is not valid JSON.") from None

        # ---- dispatch
        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def _dispatch(self, method: str) -> None:
            try:
                if not is_loopback_host_header(self.headers.get("Host") or ""):
                    raise ApiError(403, "forbidden_host", "Forbidden host.")
                if not self._origin_ok():
                    raise ApiError(403, "forbidden_origin", "Forbidden origin.")
                url = urlsplit(self.path)
                query = parse_qs(url.query)
                if method == "GET":
                    self._get(unquote(url.path), query)
                else:
                    self._post(unquote(url.path), query)
            except ApiError as exc:
                self._refuse_unread_body(method)
                self._fail(exc.status, exc.code, exc.message, exc.field, exc.details)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception:
                log.exception("request failed")
                self._refuse_unread_body(method)
                self._fail(500, "internal", "Internal error.")

        def _refuse_unread_body(self, method: str) -> None:
            """A refused ``POST`` may leave its body unread on the keep-alive connection; parsed
            as the next request it would dodge the Origin, Host and ``X-VietQuant`` checks (a
            cross-site page controls the body bytes of a simple ``POST``), so close it."""
            if (
                method != "GET"
                or self.headers.get("Content-Length")
                or self.headers.get("Transfer-Encoding")
            ):
                self.close_connection = True

        def _get(self, path: str, query: dict[str, list[str]]) -> None:
            if path == "/":
                path = "/static/index.html"
            if path.startswith("/static/"):
                name = path.removeprefix("/static/")
                if name not in _STATIC:
                    raise ApiError(404, "not_found", "Not found.")
                self._send(200, _static_bytes(name), _STATIC[name][2])
            elif path == "/healthz":
                self._send(200, b"ok\n", "text/plain; charset=utf-8")
            elif path == "/live":
                spec, _ = app.live_spec(query)
                pinned = app._live_pin is not None
                stream = "/api/live" + (
                    f"?{urlencode(query, doseq=True)}" if query and not pinned else ""
                )
                page = render_live_page(title=spec.title, stream_path=stream)
                self._send(
                    200, page.encode("utf-8"), "text/html; charset=utf-8", csp=_LIVE_PAGE_CSP
                )
            elif path.startswith("/api/world/"):
                result = app.world.get(path, query)
                if isinstance(result, CsvFile):
                    self._send(
                        200,
                        result.text.encode("utf-8"),
                        "text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{result.name}"'},
                    )
                else:
                    self._json(result)
            elif path == "/api/catalog":
                self._json(app.catalog())
            elif path == "/api/recipes":
                self._json(endpoints.recipe_list(query))
            elif path == "/api/data":
                self._json({"workspace": str(app.workspace), "files": app.list_data()})
            elif path.startswith("/api/data/"):
                self._json(app.preview(path.removeprefix("/api/data/")))
            elif path == "/api/live":
                self._live(query)
            else:
                raise ApiError(404, "not_found", "Not found.")

        def _post(self, path: str, query: dict[str, list[str]]) -> None:
            # the language an HTML export is written in (``?lang=vi``); checked by _html
            self._export_lang = query.get("lang", ["en"])[0]
            if path == "/api/data":
                body = self._read_body(("text/csv",), MAX_CSV_BYTES)
                name = query.get("name", [""])[0]
                replace = query.get("replace", ["0"])[0] == "1"
                self._json(app.save_csv(name, body, replace), 201)
            elif path == "/api/backtest":
                self._json(app.backtest(self._json_body()))
            elif path == "/api/backtest/html":
                self._html(app.backtest(self._json_body()), "vietquant-backtest.html")
            elif path == "/api/backtest/tearsheet":
                self._html(app.backtest(self._json_body()), "vietquant-tearsheet.html", tearsheet)
            elif path == "/api/regime-study":
                self._json(app.regime_study(self._json_body()))
            elif path == "/api/regime-study/html":
                self._html(app.regime_study(self._json_body()), "vietquant-regime-study.html")
            elif path == "/api/rl-experiment":
                self._json(app.rl_experiment(self._json_body()))
            elif path == "/api/rl-experiment/html":
                self._html(app.rl_experiment(self._json_body()), "vietquant-rl-experiment.html")
            elif path.startswith("/api/data/") and path.endswith("/inspect"):
                name = path.removeprefix("/api/data/").removesuffix("/inspect")
                self._json(app.inspect(name, self._json_body()))
            elif path == "/api/book":
                self._json(app.book(self._json_body()))
            elif path == "/api/book/html":
                self._html(app.book(self._json_body()), "vietquant-orderbook.html")
            elif path == "/api/optimize":
                self._json(app.optimize(self._json_body()))
            elif path == "/api/optimize/html":
                self._html(app.optimize(self._json_body()), "vietquant-optimization.html")
            elif path == "/api/factor/validate":
                self._json(endpoints.factor_check(self._json_body()))
            elif path == "/api/factor/eval":
                self._json(app.factor_eval(self._json_body()))
            elif path == "/api/factor/eval/html":
                self._html(app.factor_eval(self._json_body()), "vietquant-factor.html")
            elif path == "/api/factor/mine":
                self._json(app.factor_mine(self._json_body()))
            elif path == "/api/factor/mine/html":
                self._html(
                    self._mined(app.factor_mine(self._json_body())), "vietquant-factor-mining.html"
                )
            elif path == "/api/portfolio":
                self._json(app.portfolio(self._json_body()))
            elif path == "/api/portfolio/html":
                self._html(app.portfolio(self._json_body()), "vietquant-portfolio.html")
            elif path == "/api/hft":
                self._json(app.hft(self._json_body()))
            elif path == "/api/hft/html":
                self._html(app.hft(self._json_body()), "vietquant-hft.html")
            elif path == "/api/mm-eval":
                self._json(app.mm_eval(self._json_body()))
            elif path == "/api/ask/plan":
                self._json(endpoints.ask_plan(self._json_body()))
            elif path == "/api/ask/run":
                self._json(endpoints.ask_run(app, self._json_body()))
            elif path in ("/api/world/search", "/api/world/fetch", "/api/world/sync"):
                self._json(
                    app.world.post(path, self._json_body()),
                    202 if path != "/api/world/search" else 200,
                )
            else:
                raise ApiError(404, "not_found", "Not found.")

        def _mined(self, result: dict[str, Any]) -> dict[str, Any]:
            if result.get("payload") is None:
                raise ApiError(
                    409, "no_result", "No expression scored; mine again before exporting."
                )
            return result

        def _html(
            self,
            result: dict[str, Any],
            filename: str,
            render: Callable[[Any], str] | None = None,
        ) -> None:
            """Send ``result``'s payload as a download: the dashboard in the export language, or
            ``render``'s page (the tearsheet, English only)."""
            lang = self._export_lang
            if lang not in PAGE_LANGUAGES:
                raise ApiError(400, "invalid_config", "lang must be en or vi.")
            try:
                validate_payload(result["payload"])
                if render is None:
                    page = render_dashboard(result["payload"], lang=lang)
                else:
                    page = render(result["payload"])
            except ValueError:
                log.exception("export failed")
                raise ApiError(500, "run_failed", _ERR_RUN) from None
            self._send(
                200,
                page.encode("utf-8"),
                "text/html; charset=utf-8",
                csp=_EXPORT_CSP,
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )

        # ---- server-sent events
        def _event(self, name: str, data: object) -> None:
            self.wfile.write(b"event: " + name.encode() + b"\ndata: " + _dumps(data) + b"\n\n")
            self.wfile.flush()

        def _live(self, query: dict[str, list[str]]) -> None:
            spec, speed = app.live_spec(query)
            if not app._streams.acquire(blocking=False):
                raise ApiError(429, "busy", "Too many live streams are open.")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self._security_headers()
                self.end_headers()
                self.close_connection = True
                self._pump(spec, speed)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            finally:
                app._streams.release()

        def _pump(self, spec: BookSpec, speed: float) -> None:
            """``meta`` then paced ``frame`` events, restarting on the next seed when a run ends;
            returns when the client disconnects (write fails) or the server shuts down."""
            interval = spec.snapshot_interval_ms / 1000 / speed
            instrument = spec.instrument
            self._event(
                "meta",
                {
                    "title": spec.title,
                    "instrument": {
                        "symbol": instrument.symbol,
                        "tick_size": float(instrument.tick_size),
                        "currency": instrument.currency,
                    },
                    "snapshot_interval_ms": spec.snapshot_interval_ms,
                },
            )
            next_at = time.monotonic()
            sent = 0
            while not app._closing.is_set():
                for frame in lab.stream_frames(spec):
                    next_at += interval
                    delay = next_at - time.monotonic()
                    if delay > 0:
                        if app._closing.wait(delay):
                            return
                    else:
                        next_at = time.monotonic()
                    self._event("frame", frame)
                    sent += 1
                    if sent == app.max_frames:
                        return
                spec = replace(spec, seed=(spec.seed + 1) % 2**32)

    return Handler
