"""The research session behind the MCP server: study, datasets, budget and the tool set.

Every backtest goes through :func:`vietquant.lab.backtest_config` and
:func:`vietquant.backtest.engine.run_backtest` (the lab path) and is recorded in the
:class:`~vietquant.research.study.Study` before its result is returned.  Nothing here reads
files outside the allowed ``--root`` directories (no root: no files at all), touches the
network or starts a process.  Run configs and search spaces are checked with
:func:`vietquant.lab.guard_untrusted_config`, and SQL data forms are not accepted.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from fnmatch import fnmatchcase
from importlib import import_module
from pathlib import Path
from typing import Any

from vietquant import analytics, lab, plugins
from vietquant import markets as market_registry
from vietquant.backtest.config import research_view_config
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import build_strategy
from vietquant.core.domain import Instrument
from vietquant.data.bars import MarketData
from vietquant.data.spec import load_data
from vietquant.experiments.registry import canonical_json, code_version, fingerprint
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import halt_status
from vietquant.mcp.registry import (
    Registry,
    RunRecord,
    RunStore,
    SessionOptions,
    ToolOutput,
    resource_link,
)
from vietquant.research.study import LockboxSpent, Study, StudyError, equity_returns

MAX_DATASETS = 64
MAX_CSV_BYTES = 64 * 1024 * 1024
_MAX_SYMBOLS = 64


class ToolError(Exception):
    """A tool refused or failed; the server reports it as ``isError`` with this message."""


def sanitize(value: Any) -> Any:
    """JSON-safe copy: Decimals as strings, non-finite floats as ``None``, tuples as lists."""
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): sanitize(v) for k, v in value.items()}
    if isinstance(value, Sequence | set | frozenset):
        return [sanitize(v) for v in value]
    if isinstance(value, datetime | date):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return sanitize(dataclasses.asdict(value))
    return str(value)


def _iso(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / 1e9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _period(timeline: Sequence[int]) -> dict[str, Any]:
    return {
        "start": _iso(timeline[0]),
        "end": _iso(timeline[-1]),
        "start_ns": timeline[0],
        "end_ns": timeline[-1],
        "bars": len(timeline),
    }


@dataclass(frozen=True, slots=True)
class Dataset:
    handle: str
    source: str
    data: MarketData
    instruments: dict[str, Instrument]
    fingerprint: str
    synthetic_seed: int | None = None


@dataclass(frozen=True, slots=True)
class Tool:
    """One MCP tool.  ``handler`` returns a JSON dict or a ``ToolOutput``.

    ``annotations`` are MCP tool hints (``readOnlyHint``, ``openWorldHint`` ...); ``meta`` is the
    tool's ``_meta`` (for example ``{"ui": {"resourceUri": "ui://..."}}`` for an app view).
    """

    name: str
    title: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None
    handler: Callable[[dict[str, Any]], dict[str, Any] | ToolOutput]
    annotations: dict[str, Any] | None = None
    meta: dict[str, Any] | None = None


# --------------------------------------------------------------------------- schema helpers


def _obj(
    properties: dict[str, Any], required: Sequence[str] = (), *, extra: bool = False
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = list(required)
    if not extra:
        schema["additionalProperties"] = False
    return schema


def _out(properties: dict[str, Any], required: Sequence[str] = ()) -> dict[str, Any]:
    return _obj(properties, required, extra=True)


_STR = {"type": "string"}
_INT = {"type": "integer"}
_BOOL = {"type": "boolean"}
_OBJ = {"type": "object"}
_DECIMAL = {"type": ["string", "integer"], "description": "decimal as a string or integer"}

_STRATEGY_FIELDS: dict[str, Any] = {
    "dataset": {"type": "string", "description": "handle from dataset_synthetic/dataset_load_csv"},
    "strategy": {"type": "string", "description": "name from the strategies tool"},
    "params": {"type": "object", "description": "strategy parameters (no *_file keys)"},
    "market": {"type": "string", "description": "venue id applied to every symbol, e.g. vn.hose"},
    "markets": {
        "type": "object",
        "description": "per-symbol venue ids overriding market",
        "additionalProperties": {"type": "string"},
    },
    "costs": _obj(
        {
            "commission_bps": _DECIMAL,
            "min_commission": _DECIMAL,
            "per_unit": _DECIMAL,
            "sell_tax_bps": _DECIMAL,
        }
    ),
    "slippage": _obj(
        {
            "model": {"type": "string", "enum": ["none", "fixed_bps", "sqrt_impact"]},
            "bps": _DECIMAL,
            "coefficient": _DECIMAL,
        },
        ["model"],
    ),
    "account": _obj(
        {
            "initial_cash": _DECIMAL,
            "currency": _STR,
            "max_leverage": _DECIMAL,
            "allow_short": _BOOL,
        }
    ),
    "execution": _obj(
        {"max_participation": _DECIMAL, "rounding": {"type": "string", "enum": ["round", "reject"]}}
    ),
    "benchmark": {"type": "string", "description": "data symbol used as the benchmark"},
    "periods_per_year": {
        "type": "integer",
        "minimum": 1,
        "maximum": 1_000_000,
        "description": "bars per year for Sharpe, volatility and CAGR; omitted: inferred from "
        "the bar spacing (12 monthly, 52 weekly, observed sessions intraday, 252 daily)",
    },
}
_RUN_KEYS = ("market", "markets", "costs", "slippage", "account", "execution", "benchmark")

# MCP tool hints of the built-in tools; tools added by install() modules declare their own.
_READS = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True}
_REGISTERS = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True}
_RECORDS = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False}
_HINTS: dict[str, dict[str, bool]] = {
    "markets": _READS,
    "strategies": _READS,
    "study_report": _READS,
    "budget": _READS,
    "audit_lookahead": _READS,
    "labels": _READS,
    "analytics": _READS,
    "dataset_synthetic": _REGISTERS,
    "dataset_load_csv": _REGISTERS,
    "backtest": _RECORDS,
    "optimize": _RECORDS,
    "walk_forward": _RECORDS,
    "factor_eval": _RECORDS,
    "factor_mine": _RECORDS,
    "portfolio_optimize": _RECORDS,
    "fund_run": _RECORDS,
    # opening the lockbox spends it for good
    "lockbox_open": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
}

# Named tool groups; patterns are fnmatch globs.  Every registered tool must match exactly one.
TOOLSETS: dict[str, tuple[str, ...]] = {
    "core": (
        "markets",
        "strategies",
        "dataset_synthetic",
        "dataset_load_csv",
        "backtest",
        "study_report",
        "lockbox_open",
        "budget",
    ),
    "research": (
        "optimize",
        "walk_forward",
        "factor_eval",
        "factor_mine",
        "audit_lookahead",
        "labels",
        "portfolio_optimize",
        "analytics",
    ),
    "data": ("runs", "run_table", "dataset_bars", "dataset_stats"),
    "macro": ("macro_*",),
    "charts": ("chart", "dashboard"),
    "fund": ("fund_*",),
    "video": ("video_*",),
    "ask": ("ask_plan", "ask_run", "recipes_list", "recipe_run", "card_verify"),
    "evals": ("evals_*", "training_reward"),
}


@dataclass(frozen=True)
class Toolset:
    """One named group of MCP tools: the globs its tool names match and the callable that adds
    the tools to a session.

    ``install(session)`` calls ``session.add_tool(Tool(...))`` for each tool (it may also add
    resources and prompts to ``session.registry``).  Every tool it adds must match one of
    ``patterns`` (fnmatch globs) and no pattern of another toolset.
    """

    patterns: tuple[str, ...]
    install: Callable[[ResearchSession], None]

    def __post_init__(self) -> None:
        patterns = self.patterns
        if (
            not isinstance(patterns, tuple)
            or not patterns
            or not all(isinstance(pattern, str) and pattern for pattern in patterns)
        ):
            raise ValueError("Toolset.patterns must be a non-empty tuple of tool-name globs")
        if not callable(self.install):
            raise ValueError("Toolset.install must be a callable install(session)")

    def owns(self, tool_name: str) -> bool:
        return any(fnmatchcase(tool_name, pattern) for pattern in self.patterns)


def _from_session(toolset: str) -> Callable[[ResearchSession], None]:
    def install(session: ResearchSession) -> None:
        if session._built is None:
            session._built = session._build_tools()
        for tool in session._built:
            if any(fnmatchcase(tool.name, pattern) for pattern in TOOLSETS[toolset]):
                session.add_tool(_hinted(tool))

    return install


def _from_module(module: str) -> Callable[[ResearchSession], None]:
    def install(session: ResearchSession) -> None:
        import_module(module).install(session)

    return install


_INSTALLERS: dict[str, Callable[[ResearchSession], None]] = {
    "core": _from_session("core"),
    "research": _from_session("research"),
    "data": _from_module("vietquant.mcp.data_tools"),
    "macro": _from_module("vietquant.mcp.macro_tools"),
    "charts": _from_module("vietquant.mcp.viz_tools"),
    "fund": _from_module("vietquant.mcp.fund_tools"),
    "video": _from_module("vietquant.mcp.video_tools"),
    "ask": _from_module("vietquant.mcp.ask_tools"),
    "evals": _from_module("vietquant.mcp.evals_tools"),
}
_BUILTIN_TOOLSETS: dict[str, Toolset] = {
    name: Toolset(patterns, _INSTALLERS[name]) for name, patterns in TOOLSETS.items()
}

toolsets: plugins.Registry[Toolset] = plugins.Registry(
    "MCP toolset",
    "vietquant.mcp_toolsets",
    lambda value: isinstance(value, Toolset),
    "a vietquant.mcp.tools.Toolset(patterns, install): patterns is a tuple of fnmatch globs "
    "that match its tool names and no other toolset's, install(session) adds the tools with "
    "session.add_tool(Tool(...))",
    lambda: _BUILTIN_TOOLSETS,
    usage="`vietquant mcp --toolsets N,...` or VIETQUANT_MCP_TOOLSETS=N,...; "
    "ResearchSession.restrict([N])",
    name_pattern=r"[a-z][a-z0-9_-]{0,47}",
)


def toolset_names() -> tuple[str, ...]:
    """Every toolset a new session installs: :data:`TOOLSETS` in order, then plugged-in ones
    by name.  Toolsets that are switched off are left out."""
    names = toolsets.names()
    return (
        *(name for name in TOOLSETS if name in names),
        *(name for name in names if name not in TOOLSETS),
    )


def _toolset(name: str) -> Toolset:
    try:
        return toolsets.get(name)
    except plugins.PluginError as exc:
        raise ToolError(str(exc)) from None


def toolset_of(name: str) -> str | None:
    """The toolset a tool belongs to, or None when no toolset covers it (a toolset that is
    switched off covers nothing)."""
    for toolset in toolset_names():
        if _toolset(toolset).owns(name):
            return toolset
    return None


def parse_toolsets(text: str) -> list[str]:
    """``"core,macro"`` to validated names; ``ToolError`` lists the valid ones."""
    names = [part.strip() for part in text.split(",") if part.strip()]
    valid = toolset_names()
    known = toolsets.known()
    for name in names:
        if name in known and name not in valid:
            _toolset(name)
    unknown = [name for name in names if name not in valid]
    if unknown or not names:
        raise ToolError(
            f"unknown toolset {', '.join(map(repr, unknown)) or repr(text)}; "
            f"valid toolsets: {', '.join(valid)}"
        )
    return names


def _hinted(tool: Tool) -> Tool:
    hints = _HINTS.get(tool.name)
    if tool.annotations is not None or hints is None:
        return tool
    return dataclasses.replace(tool, annotations={**hints, "openWorldHint": False})


_EVIDENCE_SCHEMA = _out(
    {
        "config_hash": _STR,
        "data_fingerprint": _STR,
        "code_version": _STR,
        "study": _STR,
        "n_trials": _INT,
        "research_view": _BOOL,
        "result_sha256": _STR,
    },
    ["config_hash", "data_fingerprint", "code_version", "study", "research_view"],
)


def _same_bars(a: MarketData, b: MarketData) -> bool:
    return a is b or (a.symbols == b.symbols and all(a.rows(s) == b.rows(s) for s in a.symbols))


def _reject_file_params(value: Any) -> None:
    """Strategy ``*_file`` parameters read paths; the agent gets no path access."""
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).endswith("_file"):
                raise ToolError(f"strategy parameter {key!r} would read a file; not allowed")
            _reject_file_params(item)
    elif isinstance(value, list):
        for item in value:
            _reject_file_params(item)


# --------------------------------------------------------------------------- session


class ResearchSession:
    """One study, a dataset registry and a trial budget; owns the tool implementations."""

    def __init__(
        self,
        study: Study,
        *,
        roots: Sequence[Path] = (),
        max_trials: int | None = None,
        options: SessionOptions | None = None,
    ) -> None:
        self.study = study
        self.roots = tuple(Path(root).resolve() for root in roots)
        self.max_trials = max_trials
        self.options = options or SessionOptions()
        self.datasets: dict[str, Dataset] = {}
        self.runs = RunStore(self.options.max_runs)
        self.registry = Registry()
        self._view_prints: dict[tuple[str, int], str] = {}
        self.tools: dict[str, Tool] = {}
        self._toolsets: dict[str, Toolset] = {}
        self._built: list[Tool] | None = None
        for name in toolset_names():
            self._install_toolset(name, _toolset(name))
        import_module("vietquant.mcp.guide").install(self)

    def _install_toolset(self, name: str, toolset: Toolset) -> None:
        before = len(self.tools)
        toolset.install(self)
        names = list(self.tools)
        wrong = [tool for tool in names[before:] if not toolset.owns(tool)]
        wrong += [tool for tool in names[:before] if toolset.owns(tool)]
        wrong += [tool for tool in names[before:] if self._toolset_of(tool) is not None]
        if wrong:
            raise ToolError(
                f"MCP toolset {name!r}: every tool must match exactly one toolset, and its "
                f"globs {list(toolset.patterns)} break that for {sorted(set(wrong))}"
            )
        self._toolsets[name] = toolset

    def _toolset_of(self, tool_name: str) -> str | None:
        for name, toolset in self._toolsets.items():
            if toolset.owns(tool_name):
                return name
        return None

    def add_tool(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"duplicate MCP tool {tool.name!r}")
        self.tools[tool.name] = tool

    def restrict(self, toolsets: Sequence[str] | None = None, *, read_only: bool = False) -> None:
        """Hide tools outside ``toolsets`` (None: all) and, if ``read_only``, any without
        ``readOnlyHint``.  Hidden tools vanish from tools/list and tools/call."""
        keep = None if toolsets is None else set(toolsets)
        self.tools = {
            name: tool
            for name, tool in self.tools.items()
            if (keep is None or self._toolset_of(name) in keep)
            and (not read_only or (tool.annotations or {}).get("readOnlyHint") is True)
        }

    # ------------------------------------------------------------------ datasets
    def _register(
        self,
        source: str,
        data: MarketData,
        instruments: dict[str, Instrument],
        *,
        synthetic_seed: int | None = None,
    ) -> dict:
        """Bind a handle to one dataset for the life of the session.  The same bars,
        instruments and source get the handle they already have; anything else gets a new one,
        even when its fingerprint shares the handle's prefix or equals it in full."""
        digest = fingerprint(data)
        base = handle = f"ds_{digest[:10]}"
        n = 1
        while (known := self.datasets.get(handle)) is not None:
            if (
                known.fingerprint == digest
                and known.source == source
                and known.synthetic_seed == synthetic_seed
                and known.instruments == instruments
                and _same_bars(known.data, data)
            ):
                return self._describe(known)
            n += 1
            handle = f"{base}_{n}"
        if len(self.datasets) >= MAX_DATASETS:
            raise ToolError(f"dataset registry is full ({MAX_DATASETS})")
        self.datasets[handle] = Dataset(handle, source, data, instruments, digest, synthetic_seed)
        return self._describe(self.datasets[handle])

    def _visible(self, data: MarketData) -> MarketData:
        return self.study.research_view(data) if self.study.sealed_start_ns is not None else data

    def _describe(self, dataset: Dataset) -> dict[str, Any]:
        sealed = self.study.sealed_start_ns is not None
        try:
            visible = self._visible(dataset.data)
        except StudyError as exc:
            raise ToolError(str(exc)) from None
        return {
            "dataset": dataset.handle,
            "source": dataset.source,
            "symbols": list(dataset.data.symbols),
            "period": _period(visible.timeline),
            "research_view": sealed,
            "data_fingerprint": dataset.fingerprint,
            "note": "period shows research-view bars only; the sealed lockbox is hidden"
            if sealed
            else "study is not sealed; every bar is visible",
        }

    def _dataset(self, handle: str) -> Dataset:
        try:
            return self.datasets[handle]
        except KeyError:
            raise ToolError(
                f"unknown dataset {handle!r}; known handles: {sorted(self.datasets)}"
            ) from None

    def _view_fingerprint(self, dataset: Dataset, view: MarketData) -> str:
        key = (dataset.handle, view.timeline[-1])
        if key not in self._view_prints:
            self._view_prints[key] = fingerprint(view)
        return self._view_prints[key]

    # ------------------------------------------------------------------ tools: reference
    def _markets(self, args: dict[str, Any]) -> dict[str, Any]:
        get_rulebook = getattr(market_registry, "get_rulebook", None)

        def rulebook(market_id: str) -> Any:
            if get_rulebook is None:
                return None
            try:
                book = get_rulebook(market_id)
            except (KeyError, ValueError, LookupError):
                return None
            to_dict = getattr(book, "to_dict", None)
            return sanitize(to_dict() if callable(to_dict) else book)

        def summary(market_id: str, rules: MarketRules, on: date | None = None) -> dict[str, Any]:
            return {
                "id": market_id,
                "name": rules.name,
                "currency": rules.currency,
                "lot_size": str(rules.lot_size),
                "odd_lot_allowed": rules.odd_lot_allowed,
                "settlement_days": rules.settlement_days,
                "allow_short": rules.allow_short,
                "has_price_band": rules.band is not None,
                "order_types": list(rules.order_types),
                # a market that ended (vn.hnx after 2026-12-23) says so: suspended, from, why
                **halt_status(market_registry.get_rulebook(market_id), on),
            }

        wanted, on = args.get("market"), args.get("on")
        if wanted is None:
            if on is not None:
                raise ToolError("on needs a market: rules are dated per venue")
            return {
                "markets": [
                    summary(m, market_registry.resolve_market(m))
                    for m in market_registry.list_markets()
                ],
                "rulebooks_available": get_rulebook is not None,
            }
        version = None
        try:
            rules = market_registry.resolve_market(wanted)  # also "vn.hnx->vn.hose"
            day = None if on is None else date.fromisoformat(on)
            if day is not None:
                version = market_registry.get_rulebook(wanted).in_force(day)
                rules = version.rules
        except ValueError as exc:  # an unknown market or date, or one no version covers
            raise ToolError(str(exc)) from None
        detail = summary(wanted, rules, day)
        if version is not None:
            detail["on"] = on
            detail["version"] = {
                "effective": None
                if version.effective == date.min
                else version.effective.isoformat(),
                "summary": version.summary,
                "sources": list(version.sources),
                "carried": list(version.carried),  # not documented for that period
                "unsupported": list(version.unsupported),  # what these fields cannot express
                "simulable": version.simulable,
            }
        detail["fees"] = sanitize(rules.fees)
        detail["max_order_quantity"] = sanitize(rules.max_order_quantity)
        detail["multiplier"] = str(rules.multiplier)
        detail["margin"] = sanitize(rules.margin)
        detail["notes"] = list(rules.notes)
        detail["rulebook"] = rulebook(wanted)
        return {"markets": [detail], "rulebooks_available": get_rulebook is not None}

    def _strategies(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"strategies": sanitize(lab.strategy_catalog())}

    # ------------------------------------------------------------------ tools: datasets
    def _dataset_synthetic(self, args: dict[str, Any]) -> dict[str, Any]:
        synthetic: dict[str, Any] = {
            "symbols": args.get("symbols", ["AAA", "BBB", "CCC", "DDD"]),
            "periods": args.get("days", 756),
            "seed": args["seed"],
        }
        start = args.get("start", "2019-01-01")
        synthetic["start"] = start if "T" in start else f"{start}T00:00:00Z"
        for key in ("annual_drift", "annual_vol", "n_sectors", "jump_intensity"):
            if key in args:
                synthetic[key] = args[key]
        try:
            loaded = load_data({"synthetic": synthetic})
        except lab.LabConfigError as exc:
            raise ToolError(str(exc)) from None
        return self._register(
            f"synthetic(seed={args['seed']})",
            loaded.data,
            loaded.instruments,
            synthetic_seed=args["seed"],
        )

    def _resolve_csv(self, raw: str) -> Path:
        if not self.roots:
            raise ToolError("file loading is disabled: start the server with --root DIR")
        candidate = Path(raw).expanduser()
        options = [candidate] if candidate.is_absolute() else [r / candidate for r in self.roots]
        for option in options:
            try:
                resolved = option.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if any(resolved.is_relative_to(root) for root in self.roots):
                if not resolved.is_file():
                    raise ToolError("path is not a file")
                if resolved.stat().st_size > MAX_CSV_BYTES:
                    raise ToolError(f"file exceeds {MAX_CSV_BYTES} bytes")
                return resolved
        raise ToolError("path is not a readable file under an allowed root")

    def contain_file(self, name: object, where: str) -> str:
        """Containment rule for files named inside a run config: ``--root`` files only."""
        if not isinstance(name, str):
            raise lab.LabConfigError(f"{where} must be a path string")
        try:
            return str(self._resolve_csv(name))
        except ToolError:
            raise lab.LabConfigError(
                f"{where}: file access is not available here (a file under --root is required)"
            ) from None

    def _dataset_load_csv(self, args: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve_csv(args["path"])
        try:
            dates = {
                key: args[key]
                for key in ("session", "market", "close", "off_calendar", "tz")
                if key in args
            }
            loaded = load_data({"csv": str(path), **dates})
        except (lab.LabConfigError, ValueError, OSError) as exc:
            raise ToolError(f"cannot load bars: {exc}") from None
        if len(loaded.data.symbols) > _MAX_SYMBOLS:
            raise ToolError(f"more than {_MAX_SYMBOLS} symbols")
        return self._register(f"csv:{path.name}", loaded.data, loaded.instruments)

    # ------------------------------------------------------------------ tools: runs
    def _prepare(self, args: dict[str, Any]) -> tuple[Dataset, Any, dict, dict, dict[str, Any]]:
        """Parse one run request: dataset, engine config, instruments, strategy and the
        canonical record config that fixes the trial's identity."""
        dataset = self._dataset(args["dataset"])
        name = args["strategy"]
        params = args.get("params", {})
        _reject_file_params(params)
        if name not in plugins.strategies:
            raise ToolError(f"unknown strategy {name!r}; choose from {plugins.strategies.names()}")
        spec: dict[str, Any] = {k: args[k] for k in _RUN_KEYS if args.get(k) is not None}
        markets = spec.pop("markets", None)
        if markets:
            spec["instruments"] = {symbol: {"market": m} for symbol, m in markets.items()}
        try:
            spec = lab.guard_untrusted_config(spec, self.contain_file)
            config = lab.backtest_config(spec, dataset.data.symbols)
            build_strategy(name, params)
        except (lab.LabConfigError, TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from None
        instruments = dict(dataset.instruments)
        if config.markets:
            instruments = lab.with_market_instruments(instruments, config.markets)
        record_config = {
            "dataset": dataset.fingerprint,
            "strategy": {"name": name, "params": params},
            **spec,
        }
        return dataset, config, instruments, {"name": name, "params": params}, record_config

    @staticmethod
    def _run(data: MarketData, instruments: dict, strategy: dict, config: Any) -> BacktestResult:
        try:
            return run_backtest(
                data, instruments, build_strategy(strategy["name"], strategy["params"]), config
            )
        except (ValueError, TypeError, ArithmeticError) as exc:
            raise ToolError(f"backtest failed: {type(exc).__name__}: {exc}") from None

    def budget_state(self) -> dict[str, Any]:
        used = self.study.n_trials
        sealed = self.study.sealed_start_ns
        return {
            "study": self.study.name,
            "n_trials": used,
            "max_trials": self.max_trials,
            "remaining": None if self.max_trials is None else max(self.max_trials - used, 0),
            "exhausted": self.max_trials is not None and used >= self.max_trials,
            "sealed": sealed is not None,
            "sealed_start": None if sealed is None else _iso(sealed),
        }

    def _budget(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.budget_state()

    def _backtest(self, args: dict[str, Any]) -> ToolOutput:
        state = self.budget_state()
        if state["exhausted"]:
            raise ToolError(
                f"trial budget exhausted: {state['n_trials']} of {state['max_trials']} trials"
                " used; no further backtests are allowed in this study"
            )
        dataset, config, instruments, strategy, record_config = self._prepare(args)
        sealed = self.study.sealed_start_ns is not None
        try:
            view = self._visible(dataset.data)
        except StudyError as exc:
            raise ToolError(str(exc)) from None
        config = research_view_config(config, dataset.data.symbols, view, cut=sealed)
        instruments = {s: instruments[s] for s in view.symbols}
        result = self._run(view, instruments, strategy, config)
        clock = analytics.resolve_periods_per_year(
            result.timestamps,
            args.get("periods_per_year"),
            synthetic=dataset.synthetic_seed is not None,
        )
        ppy = clock.periods_per_year
        summary = lab.summarize(result, instruments, periods_per_year=clock, config=config)
        label = f"{strategy['name']} on {dataset.handle}"
        view_print = self._view_fingerprint(dataset, view)
        try:
            trial = self.study.record_backtest(
                result,
                config=record_config,
                source="agent",
                label=label,
                periods_per_year=ppy,
                data_fingerprint=view_print,
            )
        except StudyError as exc:
            raise ToolError(f"result not recorded, so not returned: {exc}") from None
        # Use the ledger's per-period moments, not annualised Sharpe and excess kurtosis.
        summary["significance"].update(
            trial_sharpe=trial.sharpe, trial_skew=trial.skew, trial_kurtosis=trial.kurtosis
        )
        self.runs.add(
            RunRecord(
                trial_id=str(trial.id),
                trial_seq=trial.seq,
                dataset=dataset.handle,
                label=label,
                strategy=strategy,
                config=config,
                result=result,
                instruments=instruments,
                view=view,
                summary=summary,
                periods_per_year=ppy,
            )
        )
        links = run_links(str(trial.id))
        payload = sanitize(
            {
                "dataset": dataset.handle,
                "strategy": strategy,
                "period": _period(result.timestamps),
                "metrics": {
                    key: summary[key]
                    for key in ("performance", "significance", "trading", "fills", "orders")
                },
                "warnings": summary["warnings"],
                "diagnostics": summary["diagnostics"],
                "evidence": {
                    "config_hash": trial.config_hash,
                    "data_fingerprint": view_print,
                    "code_version": code_version(),
                    "study": self.study.name,
                    "trial_id": trial.id,
                    "trial_seq": trial.seq,
                    "n_trials": self.study.n_trials,
                    "research_view": sealed,
                    "result_sha256": hashlib.sha256(
                        canonical_json(result.to_dict()).encode()
                    ).hexdigest(),
                },
                "resources": {name: link["uri"] for name, link in links.items()},
            }
        )
        return ToolOutput(payload, content=tuple(links.values()))

    def _study_report(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            return sanitize(self.study.report().to_dict())
        except StudyError as exc:
            raise ToolError(str(exc)) from None

    def _lockbox_open(self, args: dict[str, Any]) -> dict[str, Any]:
        if self.study.sealed_start_ns is None:
            raise ToolError("the study has no sealed lockbox; start the server with --seal DATE")
        if args.get("force"):
            raise ToolError("MCP cannot force a lockbox open; a repeated look is not out-of-sample")
        dataset, config, instruments, strategy, record_config = self._prepare(args)
        researched = any(
            t.config_hash == fingerprint_config(record_config)
            for t in self.study.trials(with_returns=False)
        )

        def evaluate(full: MarketData) -> dict[int, float]:
            result = self._run(full, instruments, strategy, config)
            returns, stamps = equity_returns(result.equity, result.timestamps)
            return dict(zip(stamps, returns, strict=True))

        try:
            outcome = self.study.open_lockbox(
                dataset.data,
                evaluate,
                config=record_config,
                periods_per_year=analytics.resolve_periods_per_year(
                    dataset.data.timeline,
                    args.get("periods_per_year"),
                    synthetic=dataset.synthetic_seed is not None,
                ).periods_per_year,
            )
        except LockboxSpent:
            raise ToolError(
                "the lockbox was already opened; MCP cannot take a second look"
            ) from None
        except StudyError as exc:
            raise ToolError(str(exc)) from None
        return sanitize(
            {
                "lockbox": outcome.to_dict(),
                "contaminated": outcome.forced,
                "config_previously_researched": researched,
                "evidence": {
                    "config_hash": outcome.config_hash,
                    "data_fingerprint": dataset.fingerprint,
                    "code_version": code_version(),
                    "study": self.study.name,
                    "n_trials": self.study.n_trials,
                    "research_view": False,
                },
            }
        )

    # ------------------------------------------------------------------ tool table
    def _build_tools(self) -> list[Tool]:
        run_schema = _obj(_STRATEGY_FIELDS, ["dataset", "strategy"])
        dataset_out = _out(
            {
                "dataset": _STR,
                "symbols": {"type": "array", "items": _STR},
                "period": _OBJ,
                "research_view": _BOOL,
                "data_fingerprint": _STR,
            },
            ["dataset", "symbols", "period", "research_view", "data_fingerprint"],
        )
        core = [
            Tool(
                "markets",
                "Venue profiles",
                "List venue profiles (lot size, settlement, price bands, order types) or "
                "describe one, with its dated rulebook when available. With on, the rules in "
                "force on that date.",
                _obj(
                    {
                        "market": {"type": "string", "description": "venue id, e.g. vn.hose"},
                        "on": {"type": "string", "description": "YYYY-MM-DD, with a market"},
                    }
                ),
                _out({"markets": {"type": "array", "items": _OBJ}}, ["markets"]),
                self._markets,
            ),
            Tool(
                "strategies",
                "Built-in strategies",
                "List strategy names with their one-line description and default parameters.",
                _obj({}),
                _out({"strategies": _OBJ}, ["strategies"]),
                self._strategies,
            ),
            Tool(
                "dataset_synthetic",
                "Synthetic dataset",
                "Generate a seeded synthetic multi-asset daily universe and register it. "
                "Returns a dataset handle.",
                _obj(
                    {
                        "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
                        "symbols": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                            "maxItems": _MAX_SYMBOLS,
                        },
                        "days": {"type": "integer", "minimum": 30, "maximum": 10_000},
                        "start": {"type": "string", "description": "YYYY-MM-DD or ISO-8601 UTC"},
                        "annual_drift": {"type": "number"},
                        "annual_vol": {"type": "number"},
                        "n_sectors": {"type": "integer", "minimum": 1, "maximum": 16},
                        "jump_intensity": {"type": "number"},
                    },
                    ["seed"],
                ),
                dataset_out,
                self._dataset_synthetic,
            ),
            Tool(
                "dataset_load_csv",
                "Load bars CSV",
                "Load a bars CSV (symbol,timestamp,open,high,low,close,volume) from under an "
                "allowed --root and register it. Disabled without --root.",
                _obj(
                    {
                        "path": {"type": "string", "minLength": 1},
                        "session": {
                            "type": "string",
                            "enum": ["close", "end", "start", "utc_date"],
                        },
                        "market": _STR,
                        "close": _STR,
                        "tz": _STR,
                        "off_calendar": {"type": "string", "enum": ["raise", "keep", "drop"]},
                    },
                    ["path"],
                ),
                dataset_out,
                self._dataset_load_csv,
            ),
            Tool(
                "backtest",
                "Run a backtest",
                "Run one backtest through the lab engine. Every call is recorded as a study "
                "trial (source=agent) and consumes budget; the result carries evidence. With a "
                "sealed study it runs on the research view only.",
                run_schema,
                _out(
                    {
                        "dataset": _STR,
                        "period": _OBJ,
                        "metrics": _OBJ,
                        "warnings": {"type": "array", "items": _STR},
                        "diagnostics": _OBJ,
                        "evidence": _EVIDENCE_SCHEMA,
                    },
                    ["period", "metrics", "diagnostics", "evidence"],
                ),
                self._backtest,
            ),
            Tool(
                "study_report",
                "Study report",
                "Read eligibility and eligibility_reasons first. Verdict is only a numeric DSR "
                "diagnostic for the recorded trials, not a certificate of research validity.",
                _obj({}),
                _out(
                    {
                        "name": _STR,
                        "n_trials": _INT,
                        "by_source": _OBJ,
                        "eligibility": {
                            "type": "string",
                            "enum": ["blocked", "limited", "eligible_within_record"],
                        },
                        "eligibility_reasons": {"type": "array", "items": _STR},
                        "cohorts": {"type": "array", "items": _OBJ},
                        "verdict": {
                            "type": "string",
                            "enum": ["insufficient", "not_significant", "significant"],
                        },
                        "lockbox": _OBJ,
                        "notes": {"type": "array", "items": _STR},
                    },
                    [
                        "name",
                        "n_trials",
                        "eligibility",
                        "eligibility_reasons",
                        "verdict",
                        "lockbox",
                    ],
                ),
                self._study_report,
            ),
            Tool(
                "lockbox_open",
                "Open the lockbox",
                "Evaluate ONE frozen config on the sealed segment. No forced reopening over MCP.",
                run_schema,
                _out(
                    {
                        "lockbox": _OBJ,
                        "contaminated": _BOOL,
                        "config_previously_researched": _BOOL,
                        "evidence": _EVIDENCE_SCHEMA,
                    },
                    ["lockbox", "contaminated", "evidence"],
                ),
                self._lockbox_open,
            ),
            Tool(
                "budget",
                "Trial budget",
                "Trials used and remaining, and whether the lockbox is sealed.",
                _obj({}),
                _out(
                    {
                        "study": _STR,
                        "n_trials": _INT,
                        "max_trials": {"type": ["integer", "null"]},
                        "remaining": {"type": ["integer", "null"]},
                        "exhausted": _BOOL,
                        "sealed": _BOOL,
                    },
                    ["study", "n_trials", "max_trials", "remaining", "exhausted", "sealed"],
                ),
                self._budget,
            ),
        ]
        from vietquant.mcp.research_tools import build_research_tools

        return [*core, *build_research_tools(self)]


def fingerprint_config(config: object) -> str:
    """Hash a trial config exactly as :class:`Study` does."""
    from vietquant.experiments.registry import config_hash

    return config_hash(config)


def run_links(trial_id: str) -> dict[str, dict[str, Any]]:
    """``resource_link`` blocks for one recorded run (served by data_tools and viz_tools)."""
    base = f"vietquant://runs/{trial_id}"
    return {
        "summary": resource_link(
            f"{base}/summary.json",
            "summary.json",
            mime_type="application/json",
            description="metrics, warnings and evidence of this trial",
        ),
        "equity": resource_link(
            f"{base}/equity.csv",
            "equity.csv",
            mime_type="text/csv",
            description="timestamp, equity, cash, drawdown per bar",
        ),
        "trades": resource_link(
            f"{base}/trades.csv",
            "trades.csv",
            mime_type="text/csv",
            description="one row per fill",
        ),
        "chart": resource_link(
            f"{base}/charts/equity.png",
            "equity.png",
            mime_type="image/png",
            description="equity curve chart (PNG); drawdown.png and .svg variants also served",
        ),
    }
