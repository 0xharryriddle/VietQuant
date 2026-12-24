"""Research from a chat: quick market queries and long jobs in child processes.

Quick queries (a price, a book, funding) are one or two keyless REST calls made in a worker
thread with a deadline, so the event loop that runs the trading sessions never waits on the
network.  Anything that computes for longer (a Research Card from ``vietquant ask``, an
order-flow study, a session audit, a recipe) runs as ``python -m vietquant ...`` in a child
process: it cannot hold the trading loop's GIL, a crash stays in the child, and a deadline
kills it.  The child gets an allowlisted environment (:func:`child_env`: no broker keys, no
chat token, no ``VIETQUANT_ALLOW_MAINNET``), runs at a lower priority with its memory capped
(:mod:`vietquant.bot._child`), and leads its own process group, so a timeout or a cancel kills
it together with anything it started.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import os
import shutil
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

__all__ = ["Job", "Jobs", "child_env", "market_snapshot"]

_OUTPUT_MAX = 1 << 20  # bytes of stdout kept per job
_KEEP_DIRS = 100  # job folders kept on disk (newest first)
# what a research job may see of the bot's environment: paths, locale, time zone, temporary
# folders, the Python and certificate setup, thread counts (no credentials among them)
_ENV_ALLOW = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "LANG",
        "LANGUAGE",
        "TZ",
        "TMPDIR",
        "TEMP",
        "TMP",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
        "PYTHONDONTWRITEBYTECODE",
        "PYTHONHASHSEED",
        "VIRTUAL_ENV",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "MPLBACKEND",
        "MPLCONFIGDIR",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "COMSPEC",
        "PATHEXT",
        "WINDIR",
        "APPDATA",
        "LOCALAPPDATA",
        "USERPROFILE",
        "VIETQUANT_PROFILE",
        "VIETQUANT_CACHE_DIR",
        "VIETQUANT_DISABLE",
        "VIETQUANT_EVALS_CACHE",
        "VIETQUANT_EXPERIMENTS",
        "VIETQUANT_LAKE",
        "VIETQUANT_MACRO",
        "VIETQUANT_NATIVE",
        "VIETQUANT_TOP_LAYER",
    }
)


def child_env(
    environ: Mapping[str, str], *, allow: Sequence[str] = (), hide: Sequence[str] = ()
) -> dict[str, str]:
    """Allowlisted settings and operator-approved additions; never the chat token or live switch."""
    allowed = _ENV_ALLOW.union(allow)
    hidden = {"VIETQUANT_ALLOW_MAINNET", *hide}
    return {
        key: value
        for key, value in environ.items()
        if key not in hidden and (key in allowed or key.startswith("LC_"))
    }


@dataclass
class Job:
    id: int
    what: str
    argv: list[str]
    chat: int | str
    user: int
    workdir: Path
    outputs: list[Path] = field(default_factory=list)
    state: str = "queued"
    started: float = 0.0
    finished: float = 0.0
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    process: asyncio.subprocess.Process | None = None
    task: asyncio.Task[None] | None = None

    @property
    def seconds(self) -> float:
        end = self.finished or time.monotonic()
        return end - self.started if self.started else 0.0


class Jobs:
    """At most ``max_jobs`` child processes at once, each with ``timeout_s``.

    ``on_done(job)`` runs on the loop when a job ends in any state."""

    def __init__(
        self,
        root: Path,
        *,
        timeout_s: float = 900.0,
        max_jobs: int = 1,
        hide_env: Sequence[str] = (),
        pass_env: Sequence[str] = (),
        python: str = sys.executable,
        on_done: Callable[[Job], None] | None = None,
        keep_dirs: int = _KEEP_DIRS,
        max_memory_mb: float | None = None,
    ) -> None:
        self.root = root
        self.max_memory_mb = max_memory_mb
        self.keep_dirs = keep_dirs
        # job numbers restart with the bot; the run stamp keeps an old folder's files out
        self._stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.timeout_s = timeout_s
        self.python = python
        self.hide_env = set(hide_env)
        self.pass_env = tuple(pass_env)
        self.on_done = on_done or (lambda job: None)
        self._slots = asyncio.Semaphore(max_jobs)
        self._ids = itertools.count(1)
        self.jobs: dict[int, Job] = {}

    def running(self) -> list[Job]:
        return [j for j in self.jobs.values() if j.state in ("queued", "running")]

    def submit(
        self,
        what: str,
        argv: list[str],
        *,
        chat: int | str,
        user: int,
        outputs: Sequence[str] = (),
    ) -> Job:
        """Queue ``vietquant <argv>``; ``outputs`` are file names the job writes in its own
        directory (sent back when it succeeds).  ``argv`` is passed without a shell."""
        number = next(self._ids)
        workdir = self.root / f"{self._stamp}-{number:05d}"
        workdir.mkdir(parents=True, exist_ok=True)
        self._prune()
        job = Job(
            number,
            what,
            list(argv),
            chat,
            user,
            workdir,
            outputs=[workdir / name for name in outputs],
        )
        self.jobs[number] = job
        job.task = asyncio.get_running_loop().create_task(self._run(job))
        if len(self.jobs) > 200:  # forget the oldest finished jobs
            for key in sorted(self.jobs)[:50]:
                if self.jobs[key].state not in ("queued", "running"):
                    del self.jobs[key]
        return job

    def _prune(self) -> None:
        """Delete all but the newest ``keep_dirs`` job folders (never a running job's)."""
        busy = {j.workdir for j in self.running()}
        with contextlib.suppress(OSError):
            folders = sorted(p for p in self.root.iterdir() if p.is_dir())
            for path in folders[: max(0, len(folders) - self.keep_dirs)]:
                if path not in busy:
                    shutil.rmtree(path, ignore_errors=True)

    def cancel(self, number: int) -> bool:
        job = self.jobs.get(number)
        if job is None or job.state not in ("queued", "running"):
            return False
        if job.task is not None:
            job.task.cancel()
        return True

    async def _run(self, job: Job) -> None:
        env = child_env(os.environ, allow=self.pass_env, hide=tuple(self.hide_env))
        env["PYTHONUNBUFFERED"] = "1"
        try:
            async with self._slots:
                job.state = "running"
                job.started = time.monotonic()
                proc = await asyncio.create_subprocess_exec(
                    self.python,
                    "-m",
                    "vietquant.bot._child",
                    str(self.max_memory_mb or 0),
                    *job.argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    stdin=asyncio.subprocess.DEVNULL,
                    cwd=str(job.workdir),
                    env=env,
                    start_new_session=True,  # own process group: killpg reaches its children
                )
                job.process = proc
                try:
                    out, err = await asyncio.wait_for(proc.communicate(), self.timeout_s)
                except TimeoutError:
                    _kill(proc)
                    await proc.wait()
                    job.state = "timeout"
                    job.stderr = f"stopped after {self.timeout_s:.0f} s"
                    return
                job.returncode = proc.returncode
                job.stdout = out[:_OUTPUT_MAX].decode("utf-8", "replace")
                job.stderr = err[-4000:].decode("utf-8", "replace")
                job.state = "done" if proc.returncode in (0, 1) else "failed"
        except asyncio.CancelledError:
            if job.process is not None and job.process.returncode is None:
                _kill(job.process)
                with contextlib.suppress(Exception):
                    await job.process.wait()
            job.state = "cancelled"
        except OSError as exc:
            job.state = "failed"
            job.stderr = f"{type(exc).__name__}: {exc}"
        finally:
            job.finished = time.monotonic()
            if not job.started:
                job.started = job.finished
            self.on_done(job)

    async def shutdown(self) -> None:
        for job in self.running():
            if job.task is not None:
                job.task.cancel()
        tasks = [j.task for j in self.jobs.values() if j.task is not None and not j.task.done()]
        if tasks:
            await asyncio.wait(tasks, timeout=10)


def _kill(proc: asyncio.subprocess.Process) -> None:
    """Kill the job's whole process group (the child leads one)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()


# -- quick market queries ------------------------------------------------------------------------


def market_snapshot(
    coin: str,
    *,
    depth: int = 5,
    hyperliquid_url: str | None = None,
    binance_url: str | None = None,
) -> dict[str, Any]:
    """Hyperliquid's book and funding for ``coin`` next to Binance USD-M's ``<coin>USDT`` book
    ticker and premium index, from keyless REST calls (blocking; run it in a thread).

    Each venue's part is ``None`` with an ``error`` when its call failed, so one venue being
    down does not hide the other.  ``hyperliquid_url`` and ``binance_url`` replace the public
    REST hosts (a local stand-in, a testnet)."""
    from vietquant.adapters.binance_usdm import BinanceUsdmData
    from vietquant.adapters.hyperliquid import HyperliquidData

    symbol = coin.upper().removesuffix("USDT")
    out: dict[str, Any] = {"coin": symbol, "time_ns": time.time_ns()}
    try:
        hl = HyperliquidData(base_url=hyperliquid_url)
        book = hl.book(symbol)
        funding = hl.funding([symbol])
        bids = [(lv.price, lv.size) for lv in book.bids[:depth]]
        asks = [(lv.price, lv.size) for lv in book.asks[:depth]]
        out["hyperliquid"] = {
            "bids": bids,
            "asks": asks,
            "mid": (bids[0][0] + asks[0][0]) / 2 if bids and asks else None,
            "delay_ms": (book.ts_init - book.ts_event) / 1e6 if book.ts_event else None,
            "funding": funding[0].rate if funding else None,
            "funding_interval_h": funding[0].interval_ns / 3.6e12 if funding else None,
            "mark": funding[0].mark_price if funding else None,
            "open_interest": funding[0].open_interest if funding else None,
        }
    except Exception as exc:
        out["hyperliquid"] = None
        out["hyperliquid_error"] = f"{type(exc).__name__}: {exc}"
    try:
        bn = BinanceUsdmData(base_url=binance_url) if binance_url else BinanceUsdmData()
        quote = bn.book_ticker(symbol + "USDT")
        premium = bn.premium_index(symbol + "USDT")
        out["binance"] = {
            "bid": quote.bid,
            "ask": quote.ask,
            "bid_size": quote.bid_size,
            "ask_size": quote.ask_size,
            "mid": (quote.bid + quote.ask) / 2 if quote.bid and quote.ask else None,
            "delay_ms": (quote.ts_init - quote.ts_event) / 1e6 if quote.ts_event else None,
            "funding": premium.rate,
            "mark": premium.mark_price,
            "index": premium.index_price,
            "next_funding_ns": premium.next_funding_ns,
        }
    except Exception as exc:
        out["binance"] = None
        out["binance_error"] = f"{type(exc).__name__}: {exc}"
    hl_mid = (out.get("hyperliquid") or {}).get("mid")
    bn_mid = (out.get("binance") or {}).get("mid")
    if hl_mid and bn_mid:
        out["basis_bps"] = float((Decimal(hl_mid) / Decimal(bn_mid) - 1) * 10_000)
    return out
