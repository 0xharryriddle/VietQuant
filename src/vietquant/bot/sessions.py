"""Trading sessions the bot runs: start, watch, pause, tune, A/B test and stop them.

Every session is a :class:`~vietquant.runtime.node.TradingNode` built from a node config the
bot loaded at start-up, running ``run_live`` as a task on the bot's own event loop.  Commands
therefore act on the node from the loop thread that runs it, so reading the books or changing
a parameter needs no lock and never races a fill.  Research jobs that burn CPU run in child
processes (:mod:`vietquant.bot.research`), never on this loop.

Controls map onto the node's own mechanisms, so the bot adds no second path for orders:

* pause = the kill switch (open orders cancelled, new orders refused, positions kept);
* resume = the explicit re-arm, audited (who, when) in the kill-switch audit file before it acts;
* flatten = pause, then, after the cancels, reduce-only market orders that close every position
  (refused, the session stays paused, on a broker that does not enforce reduce-only);
* stop = ``request_stop`` (cancel on shutdown, recorder flushed).

What survives a restart of the bot lives in ``state_dir``: ``sessions.json`` (which sessions
were running, the parameters set from the chat, an interrupted A/B test, and whether a session
is *held*: paused or stopped from the chat, so no restart or autostart brings it back until
``/run``), ``killswitch/<session>.json`` (the node's kill-switch state; ``<session>.kill`` is its
request file, ``<session>.audit.jsonl`` its kills and re-arms, ``<session>.risk.json`` its
daily-loss window), ``rules.json`` (the last venue rules read, used when the venue cannot be
reached) and ``runs.jsonl`` (a summary of every session at its end and every hour).  When the
kill-switch state of a session is missing but its broker holds positions or open orders, a
restart or ``autostart`` does not start it: a person checks the account and runs it.

An A/B test follows Jeff Yan's case for live experiments over pure simulation: it alternates
one parameter between two values in time blocks whose order is randomised in pairs, measures
each block's equity change after a washout, and reports the difference with a Welch *t*.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import math
import os
import random
import shutil
import statistics
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.bot.config import BotConfig, SessionSpec
from vietquant.bot.monitor import MARKOUTS_S, SessionMonitor, welch
from vietquant.bot.rulescache import load_rules, save_rules
from vietquant.stats.sequential import (
    SequentialPath,
    cuped_predictable,
    mde_paired,
    msprt_sign,
    msprt_t,
    paired_differences,
    sample_size_paired,
    sequential_horizon,
    trimmed_mean,
)

__all__ = ["ABTest", "Session", "SessionError", "SessionManager"]

log = logging.getLogger("vietquant.bot.sessions")

_NS = 1_000_000_000
_TICK_S = 0.25
_BUSY = ("starting", "running", "stopping")
_SHUTDOWN = "bot shutdown"
_STOP_FROM_CHAT = "/stop"
_SUMMARY_EVERY_S = 3600.0  # runs.jsonl gets a line per running session this often
_HELD = ("paused", "stopped")
_PRUNE_PERIOD_S = 600.0


@dataclass
class Resumed:
    """One session that :meth:`SessionManager.resume_saved` tried to start again: the minutes
    it had left, the ``/set`` values applied again (``params``) or no longer allowed
    (``reset``), the A/B test the restart cut short (``ab``) and, when it did not start, the
    ``error``."""

    name: str
    minutes: float | None
    params: dict[str, str] = field(default_factory=dict)
    reset: list[str] = field(default_factory=list)
    ab: dict[str, Any] | None = None
    error: str | None = None


class SessionError(Exception):
    """A session command that cannot be carried out; ``key`` names the message, ``fields``
    fill it (see :mod:`vietquant.bot.text`)."""

    def __init__(self, key: str, **fields: Any) -> None:
        super().__init__(key)
        self.key = key
        self.fields = fields


_OUTCOMES = ("pnl", "markout")
_STATISTICS = ("mean", "median")
_MAX_PLAN_PAIRS = 10_000  # beyond this the "pairs needed" forecast is reported as unknown


@dataclass
class ABTest:
    """One parameter alternated between two values in randomised blocks.

    Blocks run in adjacent pairs, one of each value in a seeded random order.  The primary
    outcome is the **paired difference** ``d_k = outcome(A) - outcome(B)`` of the two blocks of
    pair ``k``: order randomisation makes drift (volatility, carried inventory) enter ``d`` with
    both signs, so its mean is unbiased for the effect and its spread is smaller than the
    spread of the blocks themselves.  After every complete pair the test reports an
    **always-valid** p-value and confidence sequence for the mean of ``d`` (or its median), so
    it may be read at any moment without inflating the false-positive rate, plus the minimum
    detectable effect and a forecast of the blocks still needed (:mod:`vietquant.stats.sequential`).

    ``outcome``: ``"pnl"`` (equity change per block, USD, the default) or ``"markout"``
    (markout-adjusted P&L per block in bps of turnover: markouts after ``markout_s`` seconds
    less fees; a pair in which one block did not trade has no value and is dropped).
    ``statistic``: ``"mean"`` (Gaussian mSPRT with unknown variance) or ``"median"`` (a
    distribution-free sign test, valid under the randomisation alone).  ``cuped`` adjusts each
    pair with the difference of the blocks' *previous-block* realised volatility, a covariate the
    treatment does not touch.  ``target`` is the smallest effect worth detecting in the outcome's
    unit: it drives the forecast and lets the test report futility.  ``auto_stop`` ends the test
    after the first complete pair (at least ``min_pairs``) whose sequence excludes zero, or
    whose sequence lies inside ``(-target, target)``.
    """

    session: str
    strategy_ids: tuple[str, ...]
    param: str
    values: tuple[Decimal, Decimal]
    original: dict[str, Any]
    block_s: float
    washout_s: float
    blocks: int
    seed: int
    schedule: list[int] = field(default_factory=list)
    index: int = -1
    block_started_ns: int = 0
    measure_from_ns: int = 0
    equity0: Decimal | None = None
    fills0: int = 0
    turnover0: Decimal = Decimal(0)
    results: list[dict[str, Any]] = field(default_factory=list)
    started_by: str = ""
    finished: bool = False
    outcome: str = "pnl"
    statistic: str = "mean"
    alpha: float = 0.05
    power: float = 0.8
    tau: float = 0.5
    target: float | None = None
    auto_stop: bool = False
    cuped: bool = False
    trim: float = 0.1
    markout_s: int = 10
    min_pairs: int = 4
    instruments: tuple[str, ...] = ()
    markout0: float = 0.0
    fees0: Decimal = Decimal(0)
    rv_sum: float = 0.0
    last_mids: dict[str, float] = field(default_factory=dict)
    stop_reason: str = ""
    ended: str = ""
    recorded: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.outcome not in _OUTCOMES:
            raise ValueError(f"outcome must be one of {', '.join(_OUTCOMES)}")
        if self.statistic not in _STATISTICS:
            raise ValueError(f"statistic must be one of {', '.join(_STATISTICS)}")
        for name in ("alpha", "power"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be strictly between 0 and 1")
        if not (self.tau > 0 and math.isfinite(self.tau)):
            raise ValueError("tau must be a positive number")
        if self.target is not None and not (self.target > 0 and math.isfinite(self.target)):
            raise ValueError("target must be a positive number")
        if not 0.0 <= self.trim < 0.5:
            raise ValueError("trim must be in [0, 0.5)")
        if self.markout_s not in MARKOUTS_S:
            raise ValueError(f"markout_s must be one of {MARKOUTS_S}")
        if not self.schedule:
            rng = random.Random(self.seed)
            pairs = (self.blocks + 1) // 2
            order: list[int] = []
            for _ in range(pairs):
                pair = [0, 1]
                rng.shuffle(pair)
                order += pair
            self.schedule = order[: self.blocks]

    # -- block bookkeeping, driven by the session manager's ticker -----------------------------

    def observe_mids(self, mids: dict[str, float]) -> None:
        """Add the squared mid return (bps) since the last call to this block's realised
        variance, the covariate CUPED uses for the *next* block."""
        for instrument, mid in mids.items():
            last = self.last_mids.get(instrument)
            self.last_mids[instrument] = mid
            if last is not None and last > 0 and mid > 0:
                self.rv_sum += (math.log(mid / last) * 1e4) ** 2

    def complete_pairs(self) -> int:
        return len(self.results) // 2

    # -- outcome and paired series ---------------------------------------------------------------

    def _value(self, row: dict[str, Any]) -> float:
        if self.outcome == "pnl":
            return float(row["pnl"])
        turnover = row.get("turnover") or 0.0
        if turnover <= 0 or "markout_usd" not in row:
            return math.nan
        return (row["markout_usd"] - row.get("fees", 0.0)) / turnover * 1e4

    def _series(self) -> tuple[list[float], list[float], int]:
        """Paired differences of the outcome and of the covariate, the pairs with no value
        dropped, and how many were dropped."""
        rows = self.results[: 2 * self.complete_pairs()]
        arms = [row["arm"] for row in rows]
        d = paired_differences([self._value(r) for r in rows], arms)
        covariate = ([math.nan] + [r.get("vol", math.nan) for r in rows[:-1]])[: len(rows)]
        z = paired_differences(covariate, arms)
        keep = [i for i, v in enumerate(d) if math.isfinite(v)]
        z_kept = [z[i] if math.isfinite(z[i]) else 0.0 for i in keep]
        return [d[i] for i in keep], z_kept, len(d) - len(keep)

    def analyse(self, *, plan: bool = True) -> dict[str, Any]:
        """Always-valid inference, robust statistics and (with ``plan``) the power forecast for
        the pairs finished so far.  The forecast solves the noncentral-*t* equations, so the
        per-pair stop check leaves it out."""
        d, z, dropped = self._series()
        n = len(d)
        adjusted = d
        cuped: dict[str, Any] | None = None
        if self.cuped:
            fit = cuped_predictable(d, z)
            adjusted = list(fit.adjusted)
            cuped = {"theta": fit.theta, "variance_ratio": fit.variance_ratio}
        if self.statistic == "median":
            path = msprt_sign(adjusted, alpha=self.alpha)
        else:
            path = msprt_t(adjusted, tau=self.tau, alpha=self.alpha)
        mean = sum(adjusted) / n if n else math.nan
        sd = statistics.stdev(adjusted) if n > 1 else math.nan
        sign = msprt_sign(d, alpha=self.alpha)
        last = path.last
        excludes = n >= self.min_pairs and path.significant
        futile = bool(
            self.target is not None
            and n >= self.min_pairs
            and not path.significant
            and last["lower"] > -self.target
            and last["upper"] < self.target
        )
        winner = None
        if excludes:
            winner = "A" if last["estimate"] > 0 else "B"
        decision = {
            "stop": excludes or futile,
            "reason": "excludes_zero" if excludes else "futility" if futile else "",
            "winner": winner,
        }
        return {
            "n": n,
            "dropped": dropped,
            "d": d,
            "path": path,
            "mean": mean,
            "sd": sd,
            "se": sd / math.sqrt(n) if n > 1 else math.nan,
            "median": statistics.median(d) if n else math.nan,
            "trimmed": trimmed_mean(d, self.trim) if n else math.nan,
            "sign": sign,
            "cuped": cuped,
            "decision": decision,
            "power": self._plan(n, sd, mean) if plan else {},
        }

    def _plan(self, n: int, sd: float, mean: float) -> dict[str, Any]:
        """Minimum detectable effect now and at the planned length, and the pairs still needed
        for ``target`` (or, without one, for the effect seen so far)."""
        planned = self.blocks // 2
        out: dict[str, Any] = {
            "sd": sd,
            "planned_pairs": planned,
            "mde": math.nan,
            "mde_planned": math.nan,
            "effect": None,
            "effect_is_target": self.target is not None,
            "pairs_fixed": None,
            "pairs_sequential": None,
            "eta_s": None,
        }
        if n < 2 or not sd > 0:
            return out
        out["mde"] = mde_paired(n, sd, alpha=self.alpha, power=self.power, exact=True)
        if planned >= 2:
            out["mde_planned"] = mde_paired(
                planned, sd, alpha=self.alpha, power=self.power, exact=True
            )
        effect = self.target if self.target is not None else abs(mean)
        if not effect > 0:
            return out
        out["effect"] = effect
        fixed = sample_size_paired(effect, sd, alpha=self.alpha, power=self.power, exact=False)
        seq = sequential_horizon(
            effect, sd, tau=self.tau, alpha=self.alpha, start=n, max_n=_MAX_PLAN_PAIRS
        )
        out["pairs_fixed"] = fixed if fixed <= _MAX_PLAN_PAIRS else None
        out["pairs_sequential"] = seq
        if seq is not None:
            out["eta_s"] = max(0, 2 * seq - len(self.results)) * self.block_s
        return out

    def should_stop(self) -> bool:
        """Whether ``auto_stop`` is on and the pairs so far call for stopping."""
        if not self.auto_stop or len(self.results) % 2:
            return False
        decision = self.analyse(plan=False)["decision"]
        if decision["stop"]:
            self.stop_reason = decision["reason"]
        return bool(decision["stop"])

    def summary(self) -> dict[str, Any]:
        arms: dict[int, list[float]] = {0: [], 1: []}
        fills: dict[int, int] = {0: 0, 1: 0}
        turnover: dict[int, float] = {0: 0.0, 1: 0.0}
        for row in self.results:
            arms[row["arm"]].append(row["pnl"])
            fills[row["arm"]] += row["fills"]
            turnover[row["arm"]] += row["turnover"]
        diff, se, t = welch(arms[0], arms[1])
        analysis = self.analyse()
        path: SequentialPath = analysis["path"]
        sign: SequentialPath = analysis["sign"]
        last, sign_last = path.last, sign.last
        out: dict[str, Any] = {
            "param": self.param,
            "blocks_done": len(self.results),
            "blocks": self.blocks,
            "diff": diff,
            "se": se,
            "t": t,
            "outcome": self.outcome,
            "statistic": self.statistic,
            "alpha": self.alpha,
            "pairs": analysis["n"],
            "pairs_dropped": analysis["dropped"],
            "paired": {
                "mean": analysis["mean"],
                "sd": analysis["sd"],
                "se": analysis["se"],
            },
            "sequential": {
                "method": path.method,
                "estimate": last["estimate"],
                "p": last["p"],
                "lower": last["lower"],
                "upper": last["upper"],
                "significant": analysis["decision"]["winner"] is not None,
            },
            "robust": {
                "median": analysis["median"],
                "trimmed": analysis["trimmed"],
                "trim": self.trim,
                "sign_p": sign_last["p"],
                "sign_lower": sign_last["lower"],
                "sign_upper": sign_last["upper"],
            },
            "decision": analysis["decision"],
            "power": analysis["power"],
            "cuped": analysis["cuped"],
            "stop_reason": self.stop_reason,
            "ended": self.ended,
            "recorded": self.recorded,
        }
        for arm, label in ((0, "A"), (1, "B")):
            values = arms[arm]
            mean = sum(values) / len(values) if values else math.nan
            sd = (
                math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
                if len(values) > 1
                else math.nan
            )
            rows = [r for r in self.results if r["arm"] == arm and "markout_usd" in r]
            traded = sum(r["turnover"] for r in rows)
            out[label] = {
                "value": self.values[arm],
                "n": len(values),
                "mean_pnl": mean,
                "sd": sd,
                "fills": fills[arm],
                "turnover": turnover[arm],
                "bps": (sum(values) / turnover[arm] * 1e4) if turnover[arm] else math.nan,
                "markout_bps": (
                    (sum(r["markout_usd"] - r.get("fees", 0.0) for r in rows) / traded * 1e4)
                    if traded
                    else math.nan
                ),
            }
        return out

    def ledger_row(self) -> dict[str, Any]:
        """A JSON-safe record of the finished test: design, per-pair differences, the final
        always-valid result and how it ended."""
        s = self.summary()
        analysis = self.analyse()
        return _jsonable(
            {
                "session": self.session,
                "param": self.param,
                "values": list(self.values),
                "seed": self.seed,
                "block_s": self.block_s,
                "washout_s": self.washout_s,
                "blocks_planned": self.blocks,
                "blocks_done": len(self.results),
                "outcome": self.outcome,
                "statistic": self.statistic,
                "alpha": self.alpha,
                "tau": self.tau,
                "target": self.target,
                "cuped": self.cuped,
                "auto_stop": self.auto_stop,
                "started_by": self.started_by,
                "ended": self.ended,
                "stop_reason": self.stop_reason,
                "pairs": s["pairs"],
                "pairs_dropped": s["pairs_dropped"],
                "differences": analysis["d"],
                "paired": s["paired"],
                "sequential": s["sequential"],
                "robust": s["robust"],
                "power": s["power"],
                "cuped_fit": s["cuped"],
                "arms": {k: s[k] for k in ("A", "B")},
            }
        )


def _ab_entry(test: ABTest) -> dict[str, Any]:
    return {
        "param": test.param,
        "values": [str(v) for v in test.values],
        "block": min(max(test.index, 0) + 1, test.blocks),
        "blocks": test.blocks,
    }


def _jsonable(value: Any) -> Any:
    """Decimals as strings, non-finite floats as ``None``, tuples as lists."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class Session:
    spec: SessionSpec
    state: str = "idle"
    node: Any = None
    monitor: SessionMonitor | None = None
    task: asyncio.Task[Any] | None = None
    started_ns: int = 0
    ended_ns: int = 0
    started_by: str = ""
    record_dir: Path | None = None
    recordings: list[Path] = field(default_factory=list)
    rules: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    summary: dict[str, Any] | None = None
    ab: ABTest | None = None
    last_ab: ABTest | None = None
    stop_reason: str = ""
    rules_cached: bool = False
    next_summary: float = 0.0

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def running(self) -> bool:
        return self.state in _BUSY and self.node is not None

    @property
    def paused(self) -> bool:
        return bool(self.running and self.node.runtime.risk.killed)

    def strategies(self) -> list[Any]:
        if self.node is None:
            return []
        return list(self.node.runtime.strategies)

    def tunable_strategies(self, target: str | None = None) -> list[Any]:
        found = [s for s in self.strategies() if hasattr(s, "set_param") and hasattr(s, "TUNABLE")]
        if target is not None:
            found = [s for s in found if s.id == target]
        return found


class SessionManager:
    """Owns every configured session.  All methods run on the bot's event loop.

    ``notify(kind, session, fields)`` reports what happens on its own (a session ended, an A/B
    test finished).  ``node_factory`` and ``rules_factory`` are injection points for tests."""

    def __init__(
        self,
        config: BotConfig,
        *,
        allow_live: bool = False,
        notify: Callable[[str, Session, dict[str, Any]], None] | None = None,
        node_factory: Callable[..., Any] | None = None,
        rules_factory: Callable[[list[str]], dict[str, Any]] | None = None,
        provider_factory: Callable[..., Any] | None = None,
        environ: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.allow_live = allow_live
        self.notify = notify or (lambda kind, session, fields: None)
        self._node_factory = node_factory
        self._rules_factory = rules_factory
        self._provider_factory = provider_factory
        self._environ = environ if environ is not None else os.environ
        self.sessions = {name: Session(spec) for name, spec in config.sessions.items()}
        self._ticker: asyncio.Task[None] | None = None
        self.loop_lag_ms = 0.0
        self._lag_peak_ms = 0.0
        self._saved_file = config.state_dir / "sessions.json"

    # -- lookup -------------------------------------------------------------------------------

    def get(self, name: str) -> Session:
        session = self.sessions.get(name)
        if session is None:
            raise SessionError("no_session", name=name, names=", ".join(self.sessions) or "(none)")
        return session

    def running(self, name: str) -> Session:
        session = self.get(name)
        if not session.running or session.monitor is None:
            raise SessionError("not_running", name=name)
        return session

    def active(self) -> list[Session]:
        return [s for s in self.sessions.values() if s.running]

    def live_allowed(self) -> bool:
        return (
            self.allow_live
            and self.config.allow_live
            and self._environ.get("VIETQUANT_ALLOW_MAINNET") == "1"
        )

    # -- start ---------------------------------------------------------------------------------

    async def start(
        self,
        name: str,
        *,
        minutes: float | None = None,
        by: str = "",
        rearm_by: str | None = None,
    ) -> Session:
        """Start ``name``.  An armed kill switch refuses the start unless ``rearm_by`` names who
        re-arms it (a person with the re-arm permission): that re-arm is audited first."""
        session = self.get(name)
        if session.state in _BUSY:
            raise SessionError("already_running", name=name)
        spec = session.spec
        if spec.mode == "live" and not self.live_allowed():
            raise SessionError("live_refused", name=name, mode=spec.mode)
        cfg = self._with_kill_files(name, spec.config)
        limit = spec.max_minutes
        if minutes is not None or limit is not None:
            chosen = min(x for x in (minutes, limit) if x is not None)
            run = dict(cfg.get("run") or {})
            current = run.get("duration_s")
            seconds = chosen * 60
            run["duration_s"] = seconds if current is None else min(float(current), seconds)
            cfg["run"] = run
        duration = (cfg.get("run") or {}).get("duration_s")
        until = None if duration is None else time.time() + float(duration)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        record_dir: Path | None = None
        if spec.record:
            record = dict(cfg.get("record") or {"gzip": True, "kinds": "all"})
            if "lake" not in record:
                record_dir = self.config.state_dir / "recordings" / name / stamp
                record["dir"] = str(record_dir)
                record.setdefault("gzip", True)
                record.setdefault("kinds", "all")
                cfg["record"] = record
        session.state = "starting"
        session.error = None
        session.summary = None
        session.started_by = by
        session.stop_reason = ""
        session.rules_cached = False
        unattended = by in ("restart", "autostart")
        try:
            self._check_kill_state(cfg, spec, rearm_by=None if unattended else rearm_by)
            rules: dict[str, Any] = {}
            if spec.rules == "provider" and spec.instruments:
                rules = await self._read_rules(session)
            factory = self._node_factory or _trading_node
            node = factory(
                cfg,
                base_dir=spec.base_dir,
                allow_live=spec.mode == "live" and self.live_allowed(),
                rules=rules or None,
                provider_factory=self._provider_factory,
                unattended=unattended,
                request_files=self._kill_files(cfg, spec)[2],
            )
        except Exception as exc:
            session.state = "failed"
            session.error = f"{type(exc).__name__}: {exc}"
            raise SessionError("start_failed", name=name, error=session.error) from None
        monitor = SessionMonitor(
            node.runtime,
            pairs=_pairs(node.runtime.strategies),
            limits=_limits(node),
            instruments=spec.instruments,
        )
        monitor.attach()
        session.node = node
        session.monitor = monitor
        session.rules = rules
        session.record_dir = record_dir
        session.started_ns = time.time_ns()
        session.state = "running"
        session.next_summary = time.monotonic() + _SUMMARY_EVERY_S
        session.task = asyncio.get_running_loop().create_task(self._run(session))
        self._ensure_ticker()
        previous = self._load_saved().get(name)
        entry: dict[str, Any] = {"until": until, "by": by}
        if by == "restart" and isinstance(previous, dict) and previous.get("params"):
            entry["params"] = previous["params"]  # /set values come back with the restart
        self._save(name, entry)
        if record_dir is not None and self.config.recordings_max_gb is not None:
            asyncio.get_running_loop().create_task(self._prune_recordings())
        return session

    def _with_kill_files(self, name: str, config: dict[str, Any]) -> dict[str, Any]:
        """A copy of a session's node config whose kill-switch state and request files live
        in ``state_dir/killswitch`` (the config's own directory may be read-only, as in
        Docker), unless the config names its own."""
        cfg = copy.deepcopy(config)
        kill = dict(cfg.get("killswitch") or {})
        folder = self.config.state_dir / "killswitch"
        kill.setdefault("state_file", str(folder / f"{name}.json"))
        kill.setdefault("trigger_file", str(folder / f"{name}.kill"))
        cfg["killswitch"] = kill
        return cfg

    def _kill_files(
        self, cfg: dict[str, Any], spec: SessionSpec
    ) -> tuple[Path | None, Path | None, tuple[Path, ...]]:
        """``(state file, request file, other request files)``.  The other request files stop
        the session too: the config's own default request file next to it (the one
        ``vietquant live kill CONFIG`` creates) and the directory-wide default file there that
        sessions watched before request files moved to ``state_dir``."""
        from vietquant.runtime.nodeconfig import killswitch_paths, legacy_killswitch_paths

        state_path, trigger = killswitch_paths(cfg, base_dir=spec.base_dir, mode=spec.mode)
        _, default = killswitch_paths(spec.config, base_dir=spec.base_dir, mode=spec.mode)
        _, shared = legacy_killswitch_paths(spec.config, base_dir=spec.base_dir, mode=spec.mode)
        others = (p for p in (default, shared) if p is not None and p != trigger)
        return state_path, trigger, tuple(dict.fromkeys(others))

    def kill_armed(self, name: str) -> Any:
        """The armed kill-switch state (a ``KillState``) of session ``name``'s files: an armed
        state file, a pending request file, or a state file that cannot be read; ``None`` when
        the switch is clear.  Starting the session would re-arm it."""
        from vietquant.runtime.killswitch import (
            Code,
            KillState,
            KillStateError,
            read_request,
            read_state,
        )

        spec = self.get(name).spec
        cfg = self._with_kill_files(name, spec.config)
        state_path, trigger, others = self._kill_files(cfg, spec)
        try:
            state = read_state(state_path) if state_path is not None else None
        except KillStateError as exc:
            return KillState(True, "unreadable", str(exc))
        if state is not None and state.armed:
            return state
        for path in (trigger, *others):
            if path is not None and path.exists():
                return KillState(True, Code.FILE, read_request(path) or "")
        return None

    def _check_kill_state(
        self, cfg: dict[str, Any], spec: SessionSpec, *, rearm_by: str | None
    ) -> None:
        """Before a start: an armed switch (state file, request file) refuses it, here, so that
        the failure is a ``start_failed`` and not a session that dies as it begins, unless
        ``rearm_by`` names the person who re-arms it: the audit line is written and synced
        first, then every request file is removed, and only then the state file records
        ``armed: false`` (no audit, no re-arm; a request file that cannot be removed keeps the
        state file armed)."""
        from vietquant.runtime.killswitch import KillStateError, read_state
        from vietquant.runtime.killswitch import reset as reset_kill_files

        state_path, trigger, others = self._kill_files(cfg, spec)
        try:
            state = read_state(state_path) if state_path is not None else None
        except KillStateError:
            return  # the node reports an unreadable file itself
        pending = [p for p in (trigger, *others) if p is not None and p.exists()]
        if not (state is not None and state.armed) and not pending:
            return
        if rearm_by is None:
            what = f"{state.code}: {state.reason}" if state and state.armed else f"{pending[0]}"
            raise RuntimeError(
                f"kill switch is armed ({what}); check the account, then a person with the "
                "re-arm permission runs the session"
            )
        reset_kill_files(
            state_path, trigger, time.time_ns(), by=rearm_by, reason="/run", more_requests=others
        )

    async def _read_rules(self, session: Session) -> dict[str, Any]:
        """The venues' rules for the session's instruments; the rules read last time when the
        venues cannot be reached (``session.rules_cached``)."""
        instruments = session.spec.instruments
        cache = self.config.state_dir / "rules.json"
        make_rules = self._rules_factory or _provider_rules
        try:
            rules = await asyncio.to_thread(make_rules, instruments)
        except Exception as exc:
            cached = await asyncio.to_thread(load_rules, cache, instruments)
            if cached is None:
                raise
            log.warning(
                "%s: cannot read the venue rules (%s: %s); starting on the saved ones",
                session.name,
                type(exc).__name__,
                exc,
            )
            session.rules_cached = True
            return cached
        try:
            await asyncio.to_thread(save_rules, cache, rules)
        except OSError as exc:
            log.warning("cannot write %s: %s", cache, exc)
        return rules

    async def _run(self, session: Session) -> None:
        node = session.node
        error = None
        try:
            await node.run_live(install_signal_handlers=False)
        except asyncio.CancelledError:
            error = "cancelled"
        except Exception as exc:
            log.exception("session %s failed", session.name)
            error = f"{type(exc).__name__}: {exc}"
        session.ended_ns = time.time_ns()
        session.error = error
        session.state = "failed" if error else "finished"
        monitor = session.monitor
        if monitor is not None:
            monitor.tick()
            session.summary = self._summary(session)
        if session.record_dir is not None and session.record_dir.exists():
            session.recordings.append(session.record_dir)
        interrupted = _ab_entry(session.ab) if session.ab is not None else None
        if session.ab is not None:
            self._finish_ab(session, stopped=True)
        from vietquant.runtime.node import UNATTENDED_REFUSAL

        killed = bool(node.runtime.risk.killed)
        lost = error is not None and UNATTENDED_REFUSAL in error
        if session.stop_reason.startswith(_STOP_FROM_CHAT):  # told to stop: stays stopped
            self.hold(session.name, "stopped")
        elif killed or lost:  # paused, tripped on its own, or its kill state was lost
            self.hold(session.name, "paused")
        elif session.stop_reason != _SHUTDOWN:  # ended by itself: autostart may start it again
            self._save(session.name, None)
        if session.stop_reason == _SHUTDOWN and interrupted is not None:
            self._update_entry(session.name, ab=interrupted)  # a restart reports it was cut
        self._append_run(session, "end")
        self.notify("ended", session, {"error": error})

    def _summary(self, session: Session) -> dict[str, Any]:
        monitor = session.monitor
        assert monitor is not None and session.node is not None
        pnl = monitor.pnl()
        return {
            "net": pnl["net"],
            "fees": pnl["fees"],
            "fills": pnl["fills"],
            "turnover": pnl["turnover"],
            "killed": session.node.runtime.risk.killed,
            "kill_reason": session.node.runtime.risk.kill_reason,
        }

    def _append_run(self, session: Session, event: str) -> None:
        """One line of ``runs.jsonl`` per session at its end and every hour while it runs: the
        record that outlives the bot's memory, for comparing sessions over days."""
        summary = session.summary if event == "end" else self._summary(session)
        if summary is None:
            return
        row = _jsonable(
            {
                "time": datetime.now(UTC).isoformat(timespec="seconds"),
                "event": event,
                "session": session.name,
                "mode": session.spec.mode,
                "started": datetime.fromtimestamp(session.started_ns / _NS, UTC).isoformat(
                    timespec="seconds"
                ),
                "state": session.state,
                "error": session.error,
                "started_by": session.started_by,
                **summary,
            }
        )
        try:
            path = self.config.state_dir / "runs.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        except (OSError, ValueError) as exc:
            log.warning("cannot append to runs.jsonl: %s", exc)

    # -- controls -------------------------------------------------------------------------------

    def pause(self, name: str, *, by: str = "") -> Session:
        session = self.running(name)
        session.node.kill(f"paused from chat by {by}" if by else "paused from chat")
        self.hold(name, "paused")
        return session

    def resume(self, name: str, *, by: str, reason: str = "") -> Session:
        """Re-arm the session's kill switch, a decision of ``by``: the audit line is written
        and synced first, then the request files are removed, then the state file is cleared.
        An ``OSError`` at any step propagates and the session stays paused, its switch armed."""
        session = self.running(name)
        if not session.node.runtime.risk.killed:
            raise SessionError("not_paused", name=name)
        session.node.reset_kill_switch(by=by, reason=reason)
        self.hold(name, None)
        return session

    def flatten(self, name: str, *, by: str = "") -> list[str]:
        """Pause the session and close its positions once the cancels are done (one flatten,
        also when its config flattens on every kill).  Returns the instruments held.  On a
        broker that does not enforce reduce-only the session is paused and nothing is sent:
        ``SessionError("flatten_refused")``."""
        session = self.running(name)
        node = session.node
        reason = f"flatten from chat by {by}" if by else "flatten from chat"
        refusal = node.flatten_refusal()
        if refusal is not None:
            node.kill(reason)
            self.hold(name, "paused")
            raise SessionError("flatten_refused", name=name, error=refusal)
        held = [p.instrument for p in node.runtime.accounting.positions() if p.quantity != 0]
        node.kill(reason, flatten=True)
        self.hold(name, "paused")
        return held

    def stop(self, name: str, *, reason: str = "") -> Session:
        session = self.running(name)
        if session.state == "running":
            session.state = "stopping"
            session.stop_reason = reason
            session.node.request_stop()
        if reason.startswith(_STOP_FROM_CHAT):
            self.hold(name, "stopped")
        return session

    def pause_all(self, *, by: str = "") -> list[str]:
        names = []
        for session in self.active():
            if not session.node.runtime.risk.killed:
                session.node.kill(f"kill-all from chat by {by}" if by else "kill-all from chat")
                self.hold(session.name, "paused")
                names.append(session.name)
        return names

    def check_param(
        self, name: str, param: str, value: Decimal, target: str | None = None
    ) -> list[Any]:
        """The strategies ``param`` would be set on; raises if the chat may not set it."""
        session = self.running(name)
        strategies = session.tunable_strategies(target)
        if not strategies:
            raise SessionError("no_strategy", name=name)
        tunable = session.spec.tunable
        for strategy in strategies:
            # A strategy's own "<id>.<param>" limit wins over the session-wide one, also when
            # the command names no strategy and so reaches every strategy at once.
            bounds = tunable.get(f"{strategy.id}.{param}", tunable.get(param))
            if bounds is None:
                allowed = ", ".join(sorted(tunable)) or "(none)"
                raise SessionError("set_not_tunable", param=param, allowed=allowed)
            lo, hi = bounds
            if not lo <= value <= hi:
                raise SessionError("set_bounds", param=param, lo=lo, hi=hi)
        for strategy in strategies:
            if param not in strategy.TUNABLE:
                raise SessionError(
                    "set_not_tunable", param=param, allowed=", ".join(strategy.TUNABLE)
                )
        return strategies

    def set_param(
        self,
        name: str,
        param: str,
        value: Decimal,
        target: str | None = None,
        *,
        persist: bool = True,
    ) -> list[tuple[str, Any, Any]]:
        """Apply ``param = value`` to the session's tunable strategies (or ``target``); returns
        ``(strategy id, old, new)`` per strategy.  The value is saved with the session, and a
        restart of the bot applies it again (``persist=False``: that restart itself)."""
        test = self.get(name).ab
        if test is not None and test.param == param:
            raise SessionError("ab_busy", name=name)
        changes = []
        for strategy in self.check_param(name, param, value, target):
            old = strategy.params().get(param)
            new = strategy.set_param(param, value)
            changes.append((strategy.id, old, new))
        self._refresh_limits(self.get(name))
        if persist:
            entry = self._load_saved().get(name)
            params = dict(entry.get("params") or {}) if isinstance(entry, dict) else {}
            for sid, _, new in changes:
                params[f"{sid}.{param}"] = str(new)
            self._update_entry(name, params=params)
        return changes

    def _refresh_limits(self, session: Session) -> None:
        """Position limits behind the position alert follow a changed ``max_position``."""
        if session.monitor is not None and session.node is not None:
            session.monitor.limits = _limits(session.node)

    def params(self, name: str) -> dict[str, dict[str, Any]]:
        session = self.running(name)
        return {s.id: s.params() for s in session.tunable_strategies()}

    # -- A/B tests --------------------------------------------------------------------------

    def start_ab(
        self,
        name: str,
        param: str,
        a: Decimal,
        b: Decimal,
        *,
        block_min: float,
        blocks: int,
        washout_s: float = 30.0,
        target: str | None = None,
        seed: int | None = None,
        by: str = "",
        outcome: str = "pnl",
        statistic: str = "mean",
        alpha: float = 0.05,
        effect: float | None = None,
        auto_stop: bool = False,
        cuped: bool = False,
    ) -> ABTest:
        session = self.running(name)
        if session.ab is not None:
            raise SessionError("ab_busy", name=name)
        strategies = self.check_param(name, param, a, target)
        self.check_param(name, param, b, target)
        if blocks < 2 or block_min * 60 <= washout_s:
            raise ValueError("need at least 2 blocks, each longer than the washout")
        test = ABTest(
            session=name,
            strategy_ids=tuple(s.id for s in strategies),
            param=param,
            values=(a, b),
            original={s.id: s.params().get(param) for s in strategies},
            block_s=block_min * 60,
            washout_s=washout_s,
            blocks=blocks,
            seed=seed if seed is not None else random.SystemRandom().randrange(1, 1_000_000),
            started_by=by,
            outcome=outcome,
            statistic=statistic,
            alpha=alpha,
            target=effect,
            auto_stop=auto_stop,
            cuped=cuped,
            instruments=tuple(
                dict.fromkeys(
                    i for s in strategies if isinstance(i := getattr(s, "instrument", None), str)
                )
            ),
        )
        session.ab = test
        self._next_block(session, time.time_ns())
        self._ensure_ticker()
        return test

    def stop_ab(self, name: str) -> ABTest:
        session = self.get(name)
        if session.ab is None:
            raise SessionError("ab_none", name=name)
        test = session.ab
        self._finish_ab(session, stopped=True, ended="stopped")
        return test

    def _apply(self, session: Session, test: ABTest, values: dict[str, Any]) -> None:
        for strategy in session.tunable_strategies():
            if strategy.id in values and values[strategy.id] is not None:
                strategy.set_param(test.param, values[strategy.id])
        self._refresh_limits(session)

    def _next_block(self, session: Session, now: int) -> None:
        test = session.ab
        assert test is not None
        test.index += 1
        if test.index >= test.blocks:
            self._finish_ab(session, stopped=False, ended="completed")
            return
        arm = test.schedule[test.index]
        self._apply(session, test, {sid: test.values[arm] for sid in test.strategy_ids})
        test.block_started_ns = now
        test.measure_from_ns = now + int(test.washout_s * _NS)
        test.equity0 = None
        test.rv_sum = 0.0
        test.last_mids.clear()
        self._update_entry(session.name, ab=_ab_entry(test))  # a restart reports it was cut

    def _step_ab(self, session: Session, now: int) -> None:
        test = session.ab
        monitor = session.monitor
        if test is None or monitor is None:
            return
        if test.equity0 is None and now >= test.measure_from_ns:
            test.equity0 = monitor.rt.accounting.equity
            test.fills0 = monitor.pnl()["fills"]
            test.turnover0 = monitor.turnover
            test.markout0 = monitor.markout_value(test.markout_s)
            test.fees0 = monitor.fees
        if test.equity0 is not None:
            mids = {}
            for instrument in test.instruments:
                mid = monitor.rt.cache.mid(instrument)
                if mid is not None:
                    mids[instrument] = float(mid)
            test.observe_mids(mids)
        if now >= test.block_started_ns + int(test.block_s * _NS) and test.equity0 is not None:
            pnl = monitor.pnl()
            test.results.append(
                {
                    "arm": test.schedule[test.index],
                    "pnl": float(monitor.rt.accounting.equity - test.equity0),
                    "fills": pnl["fills"] - test.fills0,
                    "turnover": float(monitor.turnover - test.turnover0),
                    "markout_usd": monitor.markout_value(test.markout_s) - test.markout0,
                    "fees": float(monitor.fees - test.fees0),
                    "vol": math.sqrt(test.rv_sum),
                }
            )
            if test.should_stop():
                self._finish_ab(session, stopped=False, ended="auto_stop")
                return
            self._next_block(session, now)

    def _finish_ab(self, session: Session, *, stopped: bool, ended: str = "stopped") -> None:
        test = session.ab
        if test is None:
            return
        test.finished = True
        test.ended = ended
        session.ab = None
        session.last_ab = test
        self._update_entry(session.name, ab=None)
        if session.running:
            try:
                self._apply(session, test, test.original)
            except Exception:  # the node is shutting down; nothing left to restore
                log.debug("could not restore %s on %s", test.param, session.name)
        self._record_ab(test)
        if not stopped:
            self.notify("ab_finished", session, {"test": test})

    def _record_ab(self, test: ABTest) -> None:
        """Append the finished test to ``ab_tests.jsonl`` in the state directory and count it as a
        trial of the session's :class:`~vietquant.research.study.Study`, so that picking the best
        of many A/B results is deflated like any other search.  A failure is logged and kept in
        ``test.recorded``; it never touches the session."""
        info: dict[str, Any] = {}
        try:
            row = test.ledger_row()
            ledger = self.config.state_dir / "ab_tests.jsonl"
            ledger.parent.mkdir(parents=True, exist_ok=True)
            with ledger.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            info["ledger"] = str(ledger)
        except Exception as exc:
            log.warning("could not write the A/B ledger: %s", exc)
            info["ledger_error"] = str(exc)
        differences = test.analyse()["d"]
        if len(differences) < 2:
            info["study_error"] = "fewer than 2 complete pairs: not recorded as a study trial"
        else:
            try:
                from vietquant.research.study import Study

                study = Study.open(
                    f"bot-ab-{test.session}",
                    path=self.config.state_dir / "experiments.db",
                    hypothesis=f"live A/B tests of {test.session} parameters",
                )
                trial = study.record(
                    differences,
                    config={
                        "session": test.session,
                        "param": test.param,
                        "values": [str(v) for v in test.values],
                        "outcome": test.outcome,
                        "statistic": test.statistic,
                        "block_s": test.block_s,
                        "seed": test.seed,
                    },
                    kind="custom",
                    source="bot-ab",
                    label=f"{test.param} {test.values[0]} vs {test.values[1]}",
                    periods_per_year=max(1, round(365 * 86400 / (2 * test.block_s))),
                )
                info["study"] = study.name
                info["trial"] = trial.seq
                info["study_trials"] = study.n_trials
            except Exception as exc:
                log.warning("could not record the A/B test as a study trial: %s", exc)
                info["study_error"] = str(exc)
        test.recorded = info

    # -- restarts and disk -------------------------------------------------------------------

    def _load_saved(self) -> dict[str, Any]:
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(self._saved_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        return {}

    def _save(self, name: str, entry: dict[str, Any] | None) -> None:
        """Remember (or forget) a running session in ``sessions.json`` so that a restarted bot,
        after a crash, a host reboot or a new container, can start it again."""
        data = self._load_saved()
        if entry is None:
            if data.pop(name, None) is None:
                return
        else:
            data[name] = entry
        try:
            self._saved_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._saved_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
            tmp.replace(self._saved_file)
        except OSError as exc:  # a full disk must not stop trading; the restart is lost only
            log.warning("cannot write %s: %s", self._saved_file, exc)

    def _update_entry(self, name: str, **fields: Any) -> None:
        """Change fields of a saved session entry (``None`` drops a field); a session with no
        entry is left alone."""
        entry = self._load_saved().get(name)
        if not isinstance(entry, dict):
            return
        entry = dict(entry)
        for key, value in fields.items():
            if value is None:
                entry.pop(key, None)
            else:
                entry[key] = value
        self._save(name, entry)

    def held(self, name: str) -> str | None:
        """``"paused"`` or ``"stopped"`` when the session was paused or stopped from the chat
        (or tripped its kill switch) and so is not started again, by a restart or by
        ``autostart``, until someone runs it; else ``None``."""
        entry = self._load_saved().get(name)
        held = entry.get("held") if isinstance(entry, dict) else None
        return held if held in _HELD else None

    def hold(self, name: str, kind: str | None) -> None:
        """Mark the session held (``"paused"``, ``"stopped"``) or release it (``None``)."""
        data = self._load_saved()
        entry = data.get(name)
        entry = dict(entry) if isinstance(entry, dict) else {}
        if kind is None:
            if "held" not in entry:
                return
            del entry["held"]
        else:
            entry["held"] = kind
        self._save(name, entry or None)

    async def resume_saved(self) -> list[Resumed]:
        """Start again every session that was running when the bot last stopped without being
        told to stop it (a ``docker stop``, a crash, a reboot), for the minutes it had left,
        with the parameters that were set from the chat.  Held sessions (paused or stopped
        from the chat) and live sessions are never started on their own.  A session that
        fails to start keeps its entry, so that a later try (the bot's retry) can start it."""
        resumed = []
        for name in sorted(self._load_saved()):
            one = await self.resume_one(name)
            if one is not None:
                resumed.append(one)
        return resumed

    async def resume_one(self, name: str) -> Resumed | None:
        """:meth:`resume_saved` for one session; ``None`` when there is nothing to start."""
        entry = self._load_saved().get(name)
        session = self.sessions.get(name)
        if session is None or not isinstance(entry, dict):
            self._save(name, None)
            return None
        if entry.get("held") in _HELD:
            return None  # stays held; /run starts it
        until = entry.get("until")
        minutes = None if until is None else (float(until) - time.time()) / 60
        if (
            session.spec.mode == "live"
            or session.state in _BUSY
            or (minutes is not None and minutes < 1)
        ):
            self._save(name, None)
            return None
        try:
            await self.start(name, minutes=minutes, by="restart")
        except SessionError as exc:
            log.warning("could not resume %s: %s %s", name, exc.key, exc.fields)
            return Resumed(name, minutes, error=str(exc.fields.get("error", exc.key)))
        return self._reapply(name, minutes, entry)

    def _reapply(self, name: str, minutes: float | None, entry: dict[str, Any]) -> Resumed:
        """Set the parameters the entry says were set from the chat (checked against today's
        bounds); the ones that no longer pass, or fail, are reported as reset."""
        applied: dict[str, str] = {}
        reset: list[str] = []
        params = entry.get("params")
        for key, raw in sorted(params.items()) if isinstance(params, dict) else []:
            sid, _, param = str(key).rpartition(".")
            try:
                self.set_param(name, param, Decimal(str(raw)), sid or None, persist=False)
                applied[str(key)] = str(raw)
            except (SessionError, ValueError, ArithmeticError) as exc:
                log.warning("%s: %s = %s not applied again: %s", name, key, raw, exc)
                reset.append(f"{key} = {raw}")
        if reset:  # keep only what was applied, so the next restart does not retry it
            self._update_entry(name, params=applied or None)
        ab = entry.get("ab")
        if ab is not None:
            self._update_entry(name, ab=None)
        return Resumed(name, minutes, params=applied, reset=reset, ab=ab if ab else None)

    async def prune_recordings(self) -> list[Path]:
        """Delete the oldest recordings until the rest fit ``recordings_max_gb``: whole runs of
        sessions that are not running first, then the finished UTC-day folders of the running
        ones.  Returns what was removed."""
        limit = self.config.recordings_max_gb
        if limit is None:
            return []
        keep = {s.record_dir for s in self.sessions.values() if s.running}
        removed = await asyncio.to_thread(
            prune_recordings, self.config.state_dir / "recordings", limit * 1e9, keep
        )
        if removed:
            gone = set(removed)
            for session in self.sessions.values():
                session.recordings = [p for p in session.recordings if p not in gone]
            log.info("removed %d old recording(s) to stay under %g GB", len(removed), limit)
        return removed

    async def _prune_recordings(self) -> None:
        with contextlib.suppress(Exception):
            await self.prune_recordings()

    def last_recording(self, name: str) -> Path | None:
        """The newest recording folder of a session that is not being written now: from this
        run or, after a restart, from disk."""
        self.get(name)
        root = self.config.state_dir / "recordings" / name
        live = {s.record_dir for s in self.sessions.values() if s.running}
        try:
            runs = [p for p in root.iterdir() if p.is_dir() and p not in live]
        except OSError:
            return None
        return max(runs, key=lambda p: p.name, default=None)

    # -- the ticker --------------------------------------------------------------------------

    def _ensure_ticker(self) -> None:
        if self._ticker is None or self._ticker.done():
            self._ticker = asyncio.get_running_loop().create_task(self._tick_forever())

    async def _tick_forever(self) -> None:
        loop = asyncio.get_running_loop()
        expected = loop.time() + _TICK_S
        while self.active():
            await asyncio.sleep(max(0.0, expected - loop.time()))
            now_loop = loop.time()
            lag_ms = max(0.0, (now_loop - expected) * 1000)
            self.loop_lag_ms = lag_ms
            self._lag_peak_ms = max(self._lag_peak_ms, lag_ms)
            expected = now_loop + _TICK_S
            now = time.time_ns()
            for session in self.active():
                monitor = session.monitor
                if monitor is None:
                    continue
                try:
                    monitor.tick(loop_lag_ms=lag_ms)
                    if session.ab is not None:
                        self._step_ab(session, now)
                    if time.monotonic() >= session.next_summary:
                        session.next_summary = time.monotonic() + _SUMMARY_EVERY_S
                        self._append_run(session, "hour")
                except Exception:
                    log.exception("monitor tick failed for %s", session.name)

    def take_lag_peak_ms(self) -> float:
        """The worst event-loop lag since the last call (the bot's one loop alert reads it)."""
        peak, self._lag_peak_ms = self._lag_peak_ms, 0.0
        return peak

    async def shutdown(self, timeout_s: float = 30.0) -> None:
        """Stop every running session and wait for them to finish."""
        tasks = []
        for session in self.active():
            if session.state == "running":
                session.state = "stopping"
                session.stop_reason = _SHUTDOWN
                session.node.request_stop()
            if session.task is not None:
                tasks.append(session.task)
        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=timeout_s)
            for task in pending:
                task.cancel()
        if self._ticker is not None:
            self._ticker.cancel()


def prune_recordings(
    root: Path,
    max_bytes: float,
    keep: Collection[Path | None] = frozenset(),
    today: str | None = None,
) -> list[Path]:
    """Delete the oldest recordings under ``root`` (``<session>/<UTC start>/``) until the rest
    take at most ``max_bytes``.  Runs in ``keep`` (running sessions) are not removed whole; when
    that is not enough, their day folders (``YYYY-MM-DD``) before ``today`` (default: the UTC
    date) are, oldest first, because the recorder has closed them.  Returns the directories
    removed, in that order."""
    if not root.is_dir():
        return []
    sized: list[tuple[str, Path, int]] = []
    total = 0
    for session_dir in root.iterdir():
        if not session_dir.is_dir():
            continue
        for run in session_dir.iterdir():
            if not run.is_dir():
                continue
            size = _tree_size(run)
            total += size
            if run not in keep:
                sized.append((run.name, run, size))
    removed = []
    for _, run, size in sorted(sized):  # names are UTC stamps: oldest first
        if total <= max_bytes:
            return removed
        shutil.rmtree(run, ignore_errors=True)
        total -= size
        removed.append(run)
    if total > max_bytes:
        cutoff = today or datetime.now(UTC).date().isoformat()
        days = sorted(
            (day.name, day, _tree_size(day))
            for run in keep
            if run is not None and run.is_dir()
            for day in run.iterdir()
            if day.is_dir() and _is_day(day.name) and day.name < cutoff
        )
        for _, day, size in days:
            if total <= max_bytes:
                break
            shutil.rmtree(day, ignore_errors=True)
            total -= size
            removed.append(day)
    return removed


def _is_day(name: str) -> bool:
    try:
        datetime.strptime(name, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _tree_size(path: Path) -> int:
    size = 0
    stack = [path]
    while stack:
        with os.scandir(stack.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    size += entry.stat(follow_symlinks=False).st_size
    return size


def _provider_rules(instruments: list[str]) -> dict[str, Any]:
    from vietquant.adapters.rules import provider_rules

    return provider_rules(instruments)


def _trading_node(config: dict[str, Any], **kwargs: Any) -> Any:
    from vietquant.runtime.node import TradingNode

    return TradingNode(config, **kwargs)


def _pairs(strategies: Any) -> list[tuple[str, str]]:
    pairs = []
    for strategy in strategies:
        traded = getattr(strategy, "instrument", None)
        ref = getattr(strategy, "reference", None)
        if isinstance(traded, str) and isinstance(ref, str) and (traded, ref) not in pairs:
            pairs.append((traded, ref))
    return pairs


def _limits(node: Any) -> dict[str, Decimal]:
    limits: dict[str, Decimal] = {}
    for strategy in node.runtime.strategies:
        traded = getattr(strategy, "instrument", None)
        cap = getattr(strategy, "max_position", None)
        if isinstance(traded, str) and isinstance(cap, Decimal) and cap > 0:
            limits[traded] = cap
    per = node.runtime.risk.config.max_position_by_instrument or {}
    for instrument, cap in per.items():
        limits.setdefault(instrument, Decimal(str(cap)))
    return limits
