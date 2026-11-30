"""Search accounting: count every trial, deflate the significance, open the lockbox once.

A reported Sharpe ratio is the maximum over everything its author tried.  A :class:`Study` is a
named, persistent ledger of those attempts: every backtest, sweep point, ML or RL run and agent
iteration is recorded as a :class:`Trial` (its per-period return series plus a config hash), so
:meth:`Study.report` can deflate the best result by the *true* search effort -- the Deflated
Sharpe Ratio of Bailey & López de Prado (2014) with ``n_trials`` = every recorded trial and the
Sharpe variance measured across them, and the Probability of Backtest Overfitting of Bailey,
Borwein, López de Prado & Zhu (2017) over the trials that share a timeline.

A sealed **lockbox** (:meth:`Study.seal`) is the final segment of the data.
:meth:`Study.research_view` hides it; :meth:`Study.open_lockbox` evaluates on it exactly once.  A
second open raises :class:`LockboxSpent`; ``force=True`` opens it again but marks the study
contaminated in every later report.

Limits, stated plainly.  The ledger counts what is *recorded*: a trial that never reached the
study is invisible, so ``n_trials`` is a lower bound and the deflation is a floor.  DSR and PBO
assume trials are comparable attempts at the same question; correlated trials (neighbouring
parameters) make the effective number of independent trials smaller than the count, so the
DSR here is conservative for them.  The lockbox is a bookkeeping contract, not a sandbox: it
cannot stop a researcher who reads the final bars through another path -- it makes the
violation recorded and visible.

Storage is SQLite in the experiment database (:func:`vietquant.experiments.registry.default_path`)
using the same connection settings as :class:`~vietquant.experiments.ExperimentStore`, so it is
safe across threads and processes.  Return series are stored as packed little-endian float64.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from array import array
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from vietquant import analytics
from vietquant.data.bars import MarketData
from vietquant.experiments.registry import (
    ExperimentStore,
    canonical_json,
    config_hash,
    fingerprint,
)
from vietquant.stats.overfitting import cscv, snooping_tests

__all__ = [
    "KINDS",
    "LockboxResult",
    "LockboxSpent",
    "Study",
    "StudyError",
    "StudyReport",
    "Trial",
    "list_studies",
]

KINDS = ("backtest", "sweep", "ml", "rl", "agent", "custom")
SIGNIFICANCE = 0.95  # DSR probability needed for the "significant" verdict
MIN_OBS = 20  # shorter series cannot support any verdict
_MIN_BLOCK = 5  # observations per CSCV block
_MAX_SPLITS = 16
_PBO_COMBINATIONS = 500  # seeded subset of combinations; keeps hundreds of trials tractable
_SNOOP_BOOT = 500  # stationary-bootstrap draws of the Reality Check / SPA / StepM
_SNOOP_CELLS = 400_000  # trials x observations above which the snooping tests are skipped
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS studies (
    name TEXT PRIMARY KEY,
    hypothesis TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    sealed_start_ns INTEGER,
    lockbox_hash TEXT
);
CREATE TABLE IF NOT EXISTS study_trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    study TEXT NOT NULL REFERENCES studies(name),
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    label TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    config TEXT NOT NULL,
    periods_per_year INTEGER NOT NULL,
    n_obs INTEGER NOT NULL,
    sharpe REAL NOT NULL,
    skew REAL NOT NULL,
    kurtosis REAL NOT NULL,
    grid TEXT NOT NULL,
    last_ts_ns INTEGER,
    returns BLOB NOT NULL,
    timestamps BLOB,
    created_at TEXT NOT NULL,
    UNIQUE (study, seq)
);
CREATE TABLE IF NOT EXISTS study_lockbox_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    study TEXT NOT NULL REFERENCES studies(name),
    opened_at TEXT NOT NULL,
    forced INTEGER NOT NULL,
    status TEXT NOT NULL,
    start_ns INTEGER NOT NULL,
    config_hash TEXT NOT NULL,
    data_hash TEXT NOT NULL,
    sharpe REAL,
    n_obs INTEGER,
    detail TEXT NOT NULL DEFAULT ''
);
"""


class StudyError(ValueError):
    """Invalid study operation (unknown study, bad series, sealing conflict, ...)."""


class LockboxSpent(StudyError):  # noqa: N818 - public name fixed by the contract
    """The lockbox was already opened; ``force=True`` reopens it and contaminates the study."""


# ---------------------------------------------------------------------- helpers


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _pack(values: Sequence[float] | Sequence[int], code: str) -> bytes:
    packed = array(code, values)
    if sys.byteorder == "big":
        packed.byteswap()
    return packed.tobytes()


def _unpack(blob: bytes, code: str) -> list[Any]:
    packed = array(code)
    packed.frombytes(blob)
    if sys.byteorder == "big":
        packed.byteswap()
    return packed.tolist()


def _ns(value: date | datetime | int | str, name: str = "start") -> int:
    """UTC nanoseconds of a date (midnight UTC), an aware datetime, ``YYYY-MM-DD`` or ts_ns."""
    if isinstance(value, bool):
        raise StudyError(f"{name} must be a date, an aware datetime or ts_ns")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            value = date.fromisoformat(value)
        except ValueError:
            raise StudyError(f"{name} {value!r} is not YYYY-MM-DD") from None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise StudyError(f"{name} datetime must be timezone-aware")
        delta = value - _EPOCH
    elif isinstance(value, date):
        delta = datetime(value.year, value.month, value.day, tzinfo=UTC) - _EPOCH
    else:
        raise StudyError(f"{name} must be a date, an aware datetime or ts_ns")
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


def _iso(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns // 1_000_000_000, UTC).isoformat()


def _moments(values: Sequence[float]) -> tuple[float, float, float]:
    """Per-period Sharpe (mean / sample std), skewness and non-excess kurtosis."""
    n = len(values)
    mean = math.fsum(values) / n
    std = statistics.stdev(values)
    if std <= 1e-12 * max(abs(mean), 1e-12):
        return 0.0, 0.0, 3.0
    m2 = math.fsum((x - mean) ** 2 for x in values) / n
    m3 = math.fsum((x - mean) ** 3 for x in values) / n
    m4 = math.fsum((x - mean) ** 4 for x in values) / n
    return mean / std, m3 / m2**1.5, m4 / (m2 * m2)


def _clean(value: Any) -> Any:
    """JSON-safe copy: non-finite floats become ``None``, tuples lists."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def _grid_key(timestamps: Sequence[int] | None, n: int) -> str:
    if timestamps is None:
        return f"len:{n}"
    return "ts:" + hashlib.sha256(_pack(timestamps, "q")).hexdigest()[:24]


def equity_returns(
    equity: Sequence[Any], timestamps: Sequence[int]
) -> tuple[list[float], list[int]]:
    """Per-period simple returns of an equity curve and the timestamps they belong to.

    ``returns[i] = equity[i+1] / equity[i] - 1`` at ``timestamps[i+1]``.  A period that starts
    at or below zero equity (ruin) contributes ``0.0``.
    """
    if len(equity) != len(timestamps):
        raise StudyError("equity and timestamps must have the same length")
    out: list[float] = []
    for prev, cur in zip(equity, equity[1:], strict=False):
        out.append(float(cur / prev - 1) if prev > 0 else 0.0)
    return out, list(timestamps[1:])


# ---------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class Trial:
    """One recorded attempt: its returns, config hash and derived statistics.

    ``sharpe`` is per period (not annualised); ``kurtosis`` is non-excess (3 = normal).
    """

    id: int
    study: str
    seq: int
    kind: str
    source: str
    label: str
    config: dict[str, Any]
    config_hash: str
    returns: tuple[float, ...]
    timestamps: tuple[int, ...] | None
    periods_per_year: int
    n_obs: int
    sharpe: float
    skew: float
    kurtosis: float
    created_at: str

    @property
    def annualized_sharpe(self) -> float:
        return self.sharpe * math.sqrt(self.periods_per_year)

    def to_dict(self, *, returns: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "kind": self.kind,
            "source": self.source,
            "label": self.label,
            "config": self.config,
            "config_hash": self.config_hash,
            "periods_per_year": self.periods_per_year,
            "n_obs": self.n_obs,
            "sharpe": self.sharpe,
            "annualized_sharpe": self.annualized_sharpe,
            "skew": self.skew,
            "kurtosis": self.kurtosis,
            "has_timestamps": self.timestamps is not None,
            "created_at": self.created_at,
        }
        if returns:
            out["returns"] = list(self.returns)
            out["timestamps"] = None if self.timestamps is None else list(self.timestamps)
        return _clean(out)  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class LockboxResult:
    """The one honest look at the sealed segment.

    ``sharpe`` is per period, ``annualized_sharpe`` scaled by ``periods_per_year``; ``n_obs`` the
    number of lockbox returns; ``data_hash`` the fingerprint of the lockbox bars that were
    evaluated; ``forced`` is true when this open repeated an earlier one.
    """

    sharpe: float
    annualized_sharpe: float
    n_obs: int
    config_hash: str
    opened_at: str
    data_hash: str
    start_ns: int
    forced: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _clean(
            {
                "sharpe": self.sharpe,
                "annualized_sharpe": self.annualized_sharpe,
                "n_obs": self.n_obs,
                "config_hash": self.config_hash,
                "opened_at": self.opened_at,
                "data_hash": self.data_hash,
                "start_ns": self.start_ns,
                "forced": self.forced,
            }
        )  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class StudyReport:
    """Search-adjusted verdict on a study; :meth:`to_dict` is JSON-safe.

    ``verdict`` is ``"insufficient"`` (fewer than 2 trials or the best series shorter than
    :data:`MIN_OBS`), ``"not_significant"`` (DSR below 0.95) or ``"significant"``.  ``best`` is
    the trial with the highest per-period Sharpe.  ``deflated_sharpe`` is the probability that
    its true Sharpe exceeds ``expected_max_sharpe``, the best of ``n_trials`` unskilled trials
    (per-period units, variance ``sr_variance`` measured across all trials).  ``pbo`` is
    ``None`` with ``pbo_reason`` when it cannot be computed.

    Added to the verdict (they never change it): ``track_record`` (minimum track record length of
    the best trial against zero and against the expected maximum, Bailey & López de Prado 2012),
    ``min_backtest_length`` (years needed so that ``n_trials`` unskilled strategies cannot reach
    the best annualised Sharpe, Bailey et al. 2014), ``haircut_sharpe`` (Bonferroni / Holm / BHY
    adjusted Sharpe of the best trial, Harvey & Liu 2015) and ``snooping`` (White's Reality
    Check, Hansen's SPA and Romano-Wolf StepM of the aligned trials against zero, or ``None``
    with ``snooping_reason``).
    """

    name: str
    hypothesis: str
    n_trials: int
    n_unique_configs: int
    by_source: dict[str, int]
    by_kind: dict[str, int]
    best: dict[str, Any] | None
    deflated_sharpe: float | None
    expected_max_sharpe: float | None
    sr_variance: float | None
    pbo: float | None
    pbo_reason: str | None
    pbo_detail: dict[str, Any] | None
    verdict: str
    lockbox: dict[str, Any]
    notes: list[str] = field(default_factory=list)
    track_record: dict[str, Any] | None = None
    min_backtest_length: dict[str, Any] | None = None
    haircut_sharpe: dict[str, Any] | None = None
    snooping: dict[str, Any] | None = None
    snooping_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _clean(  # type: ignore[no-any-return]
            {
                "name": self.name,
                "hypothesis": self.hypothesis,
                "n_trials": self.n_trials,
                "n_unique_configs": self.n_unique_configs,
                "by_source": self.by_source,
                "by_kind": self.by_kind,
                "best": self.best,
                "deflated_sharpe": self.deflated_sharpe,
                "expected_max_sharpe": self.expected_max_sharpe,
                "sr_variance": self.sr_variance,
                "pbo": self.pbo,
                "pbo_reason": self.pbo_reason,
                "pbo_detail": self.pbo_detail,
                "verdict": self.verdict,
                "lockbox": self.lockbox,
                "notes": self.notes,
                "track_record": self.track_record,
                "min_backtest_length": self.min_backtest_length,
                "haircut_sharpe": self.haircut_sharpe,
                "snooping": self.snooping,
                "snooping_reason": self.snooping_reason,
            }
        )

    def format(self) -> str:
        """Plain-text rendering for terminals."""
        lines = [f"study {self.name}: {self.verdict.upper()}"]
        if self.hypothesis:
            lines.append(f"  hypothesis: {self.hypothesis}")
        sources = ", ".join(f"{k}={v}" for k, v in sorted(self.by_source.items())) or "-"
        lines.append(
            f"  trials: {self.n_trials} ({sources}); distinct configs {self.n_unique_configs}"
        )
        if self.best:
            label = self.best["label"] or "(unlabelled)"
            lines.append(
                f"  best: {label}  sharpe {self.best['annualized_sharpe']:.3f}"
                f" annualised over {self.best['n_obs']} obs"
            )
        if self.deflated_sharpe is not None:
            lines.append(
                f"  deflated Sharpe probability: {self.deflated_sharpe:.4f}"
                f"  (expected max per-period SR of {self.n_trials} unskilled trials:"
                f" {self.expected_max_sharpe:.4f})"
            )
        lines.append(
            f"  PBO: {self.pbo:.3f}" if self.pbo is not None else f"  PBO: n/a ({self.pbo_reason})"
        )
        if self.snooping:
            spa = self.snooping["spa_pvalues"]["consistent"]
            lines.append(
                f"  SPA p {spa:.3f}, Reality Check p {self.snooping['rc_pvalue']:.3f},"
                f" StepM superior {len(self.snooping['superior'])} of {self.snooping['n_models']}"
            )
        if self.haircut_sharpe:
            bhy, ann = self.haircut_sharpe["bhy"], self.haircut_sharpe["annualization"]
            if bhy["haircut"] is not None:
                lines.append(
                    f"  haircut Sharpe (BHY): {bhy['adjusted_sharpe'] * ann:.3f} annualised"
                    f" ({bhy['haircut']:.0%} haircut)"
                )
        box = self.lockbox
        if box["sealed"]:
            state = (
                "contaminated" if box["contaminated"] else ("opened" if box["opened"] else "sealed")
            )
            lines.append(f"  lockbox: {state} from {box['sealed_start']}, opened {box['opened']}x")
        else:
            lines.append("  lockbox: not sealed")
        lines.extend(f"  - {note}" for note in self.notes)
        return "\n".join(lines)


# ---------------------------------------------------------------------- store


def _store(path: str | Path | None) -> ExperimentStore:
    return ExperimentStore(path)


@contextmanager
def _connect(store: ExperimentStore) -> Iterator[Any]:
    with store._connect() as conn:  # noqa: SLF001 - same package family, shared locking
        conn.executescript(_SCHEMA)
        yield conn


@contextmanager
def _transaction(conn: Any) -> Iterator[None]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def list_studies(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Every study in the database: name, hypothesis, trial count, seal and open counts."""
    with _connect(_store(path)) as conn:
        rows = conn.execute(
            "SELECT s.name, s.hypothesis, s.created_at, s.sealed_start_ns,"
            " (SELECT COUNT(*) FROM study_trials t WHERE t.study = s.name) AS n_trials,"
            " (SELECT COUNT(*) FROM study_lockbox_events e WHERE e.study = s.name) AS opened"
            " FROM studies s ORDER BY s.created_at, s.name"
        ).fetchall()
    return [
        {
            "name": r["name"],
            "hypothesis": r["hypothesis"],
            "created_at": r["created_at"],
            "n_trials": r["n_trials"],
            "sealed_start_ns": r["sealed_start_ns"],
            "lockbox_opened": r["opened"],
        }
        for r in rows
    ]


def _trial_from_row(row: Any, *, with_returns: bool = True) -> Trial:
    returns = tuple(_unpack(row["returns"], "d")) if with_returns else ()
    stamps = row["timestamps"]
    return Trial(
        id=row["id"],
        study=row["study"],
        seq=row["seq"],
        kind=row["kind"],
        source=row["source"],
        label=row["label"],
        config=json.loads(row["config"]),
        config_hash=row["config_hash"],
        returns=returns,
        timestamps=tuple(_unpack(stamps, "q")) if with_returns and stamps is not None else None,
        periods_per_year=row["periods_per_year"],
        n_obs=row["n_obs"],
        sharpe=row["sharpe"],
        skew=row["skew"],
        kurtosis=row["kurtosis"],
        created_at=row["created_at"],
    )


class Study:
    """A named, persistent ledger of every trial of one research question.

    Open with :meth:`open`; record with :meth:`record` / :meth:`record_backtest` /
    :meth:`record_batch`; judge with :meth:`report`; guard the final data with :meth:`seal`,
    :meth:`research_view` and :meth:`open_lockbox`.  Instances are cheap handles: all state is
    in the database, so several processes may record into the same study concurrently.
    """

    def __init__(self, name: str, store: ExperimentStore) -> None:
        self.name = name
        self._store = store

    @classmethod
    def open(
        cls,
        name: str,
        *,
        path: str | Path | None = None,
        hypothesis: str = "",
        create: bool = True,
    ) -> Study:
        """Open (and by default create) the study ``name``.

        Reopening sees every earlier trial.  ``hypothesis`` is stored on creation, or filled in
        later if the study had none; it never overwrites an existing one.  With
        ``create=False`` an unknown name raises :class:`StudyError`.
        """
        if not isinstance(name, str) or not name.strip():
            raise StudyError("study name must be a non-empty string")
        store = _store(path)
        with _connect(store) as conn, _transaction(conn):
            row = conn.execute("SELECT hypothesis FROM studies WHERE name = ?", (name,)).fetchone()
            if row is None:
                if not create:
                    raise StudyError(f"no study named {name!r} in {store.path}")
                conn.execute(
                    "INSERT INTO studies (name, hypothesis, created_at) VALUES (?, ?, ?)",
                    (name, hypothesis, _now()),
                )
            elif hypothesis and not row["hypothesis"]:
                conn.execute("UPDATE studies SET hypothesis = ? WHERE name = ?", (hypothesis, name))
        return cls(name, store)

    @property
    def path(self) -> Path:
        return self._store.path

    def __repr__(self) -> str:
        return f"Study({self.name!r}, n_trials={self.n_trials})"

    # ------------------------------------------------------------------ recording
    def _prepare(
        self,
        returns: Sequence[float],
        *,
        config: object,
        kind: str,
        source: str,
        label: str,
        periods_per_year: int,
        timestamps: Sequence[int] | None,
    ) -> dict[str, Any]:
        if kind not in KINDS:
            raise StudyError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
        if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int):
            raise StudyError("periods_per_year must be a positive int")
        if periods_per_year < 1:
            raise StudyError("periods_per_year must be a positive int")
        values = [float(x) for x in returns]
        if len(values) < 2:
            raise StudyError("a trial needs at least 2 return observations")
        if any(not math.isfinite(x) for x in values):
            raise StudyError("trial returns must be finite")
        stamps: list[int] | None = None
        if timestamps is not None:
            stamps = [int(t) for t in timestamps]
            if len(stamps) != len(values):
                raise StudyError("timestamps must have one entry per return")
            if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
                raise StudyError("timestamps must be strictly increasing")
        sharpe, skew, kurt = _moments(values)
        return {
            "kind": kind,
            "source": str(source),
            "label": str(label),
            "config_hash": config_hash(config),
            "config": canonical_json(config),
            "ppy": periods_per_year,
            "n_obs": len(values),
            "sharpe": sharpe,
            "skew": skew,
            "kurt": kurt,
            "grid": _grid_key(stamps, len(values)),
            "last_ts": None if stamps is None else stamps[-1],
            "returns": _pack(values, "d"),
            "timestamps": None if stamps is None else _pack(stamps, "q"),
        }

    def _insert(self, conn: Any, row: dict[str, Any]) -> int:
        seq = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM study_trials WHERE study = ?", (self.name,)
        ).fetchone()[0]
        cur = conn.execute(
            "INSERT INTO study_trials (study, seq, kind, source, label, config_hash, config,"
            " periods_per_year, n_obs, sharpe, skew, kurtosis, grid, last_ts_ns, returns,"
            " timestamps, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.name, seq, row["kind"], row["source"], row["label"], row["config_hash"],
                row["config"], row["ppy"], row["n_obs"], row["sharpe"], row["skew"], row["kurt"],
                row["grid"], row["last_ts"], row["returns"], row["timestamps"], _now(),
            ),
        )  # fmt: skip
        return int(cur.lastrowid)

    def record(
        self,
        returns: Sequence[float],
        *,
        config: object,
        kind: str = "backtest",
        source: str = "user",
        label: str = "",
        periods_per_year: int = 252,
        timestamps: Sequence[int] | None = None,
    ) -> Trial:
        """Record one trial from its per-period simple returns and return it.

        ``config`` is anything JSON-serialisable that identifies the attempt (it is hashed with
        :func:`vietquant.experiments.config_hash`).  ``timestamps`` (strictly increasing ts_ns,
        one per return) let PBO align this trial with others and let the report notice trials
        that touched the lockbox period.  Every call counts: recording the same config twice is
        two trials.
        """
        prepared = self._prepare(
            returns,
            config=config,
            kind=kind,
            source=source,
            label=label,
            periods_per_year=periods_per_year,
            timestamps=timestamps,
        )
        with _connect(self._store) as conn, _transaction(conn):
            trial_id = self._insert(conn, prepared)
            row = conn.execute("SELECT * FROM study_trials WHERE id = ?", (trial_id,)).fetchone()
        return _trial_from_row(row)

    def record_batch(self, trials: Sequence[Mapping[str, Any]]) -> int:
        """Record many trials atomically; each item holds the keyword arguments of :meth:`record`
        (``returns`` and ``config`` required).  Returns how many were recorded."""
        prepared = []
        for item in trials:
            args = dict(item)
            try:
                returns, config = args.pop("returns"), args.pop("config")
            except KeyError as exc:
                raise StudyError(f"trial is missing {exc.args[0]!r}") from None
            prepared.append(self._prepare(returns, config=config, **self._kwargs(args)))
        with _connect(self._store) as conn, _transaction(conn):
            for row in prepared:
                self._insert(conn, row)
        return len(prepared)

    @staticmethod
    def _kwargs(args: dict[str, Any]) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "kind": "backtest",
            "source": "user",
            "label": "",
            "periods_per_year": 252,
            "timestamps": None,
        }
        unknown = set(args) - set(defaults)
        if unknown:
            raise StudyError(f"unknown trial fields {sorted(unknown)}")
        return {**defaults, **args}

    def record_backtest(
        self, result: Any, *, config: object, source: str = "user", label: str = ""
    ) -> Trial:
        """Record a :class:`~vietquant.backtest.BacktestResult` as a ``backtest`` trial.

        Returns are the per-period simple returns of ``result.equity``, stamped with the
        result's timestamps.  ``periods_per_year`` is inferred from the median bar spacing.
        """
        returns, stamps = equity_returns(result.equity, result.timestamps)
        return self.record(
            returns,
            config=config,
            kind="backtest",
            source=source,
            label=label,
            periods_per_year=_infer_periods_per_year(result.timestamps),
            timestamps=stamps,
        )

    # ------------------------------------------------------------------ reading
    @property
    def n_trials(self) -> int:
        """Number of recorded trials across all sources."""
        with _connect(self._store) as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM study_trials WHERE study = ?", (self.name,)
                ).fetchone()[0]
            )

    def trials(self, *, source: str | None = None, with_returns: bool = True) -> list[Trial]:
        """Recorded trials in recording order (optionally one ``source``)."""
        sql, args = "SELECT * FROM study_trials WHERE study = ?", [self.name]
        if source is not None:
            sql, args = sql + " AND source = ?", [*args, source]
        with _connect(self._store) as conn:
            rows = conn.execute(sql + " ORDER BY seq", args).fetchall()
        return [_trial_from_row(r, with_returns=with_returns) for r in rows]

    def _study_row(self, conn: Any) -> Any:
        row = conn.execute("SELECT * FROM studies WHERE name = ?", (self.name,)).fetchone()
        if row is None:
            raise StudyError(f"study {self.name!r} no longer exists in {self.path}")
        return row

    # ------------------------------------------------------------------ lockbox
    @property
    def sealed_start_ns(self) -> int | None:
        """ts_ns where the lockbox starts, or ``None`` if not sealed."""
        with _connect(self._store) as conn:
            return self._study_row(conn)["sealed_start_ns"]

    def seal(self, start: date | datetime | int | str) -> int:
        """Seal everything at or after ``start`` as the lockbox; returns ``start`` in ts_ns.

        ``start`` is a date (midnight UTC), a timezone-aware datetime, ``YYYY-MM-DD`` or ts_ns.
        Sealing the same value again is a no-op.  A different value raises once trials exist
        or the lockbox was opened (moving the boundary after looking would defeat it).
        """
        value = _ns(start)
        with _connect(self._store) as conn, _transaction(conn):
            current = self._study_row(conn)["sealed_start_ns"]
            if current == value:
                return value
            if current is not None:
                n = conn.execute(
                    "SELECT (SELECT COUNT(*) FROM study_trials WHERE study = ?)"
                    " + (SELECT COUNT(*) FROM study_lockbox_events WHERE study = ?)",
                    (self.name, self.name),
                ).fetchone()[0]
                if n:
                    raise StudyError(
                        f"study {self.name!r} is already sealed at {_iso(current)}; the"
                        " boundary cannot move once trials or a lockbox open exist"
                    )
            conn.execute(
                "UPDATE studies SET sealed_start_ns = ? WHERE name = ?", (value, self.name)
            )
        return value

    def research_view(self, data: MarketData) -> MarketData:
        """``data`` strictly before the lockbox start (unchanged when not sealed).

        Develop and tune only on this view.  The first call also records the fingerprint of the
        lockbox bars it saw, so :meth:`report` can show if that data changed before opening.
        """
        start = self.sealed_start_ns
        if start is None:
            return data
        timeline = data.timeline
        if not timeline or timeline[0] >= start:
            raise StudyError("no bars before the lockbox start; nothing to research on")
        self._note_lockbox_hash(data, start)
        if timeline[-1] < start:
            return data
        return data.between(timeline[0], start - 1)

    def _note_lockbox_hash(self, data: MarketData, start: int) -> None:
        if data.timeline[-1] < start:
            return
        with _connect(self._store) as conn:
            if self._study_row(conn)["lockbox_hash"] is not None:
                return
        digest = fingerprint(data.between(start, data.timeline[-1]))
        with _connect(self._store) as conn:
            conn.execute(
                "UPDATE studies SET lockbox_hash = ? WHERE name = ? AND lockbox_hash IS NULL",
                (digest, self.name),
            )

    def open_lockbox(
        self,
        data: MarketData,
        evaluate: Callable[[MarketData], Sequence[float] | Mapping[int, float]],
        *,
        config: object,
        force: bool = False,
        periods_per_year: int = 252,
    ) -> LockboxResult:
        """Evaluate the one frozen ``config`` on the sealed segment; allowed once.

        ``evaluate(full_data)`` receives the FULL ``data`` (the pre-lockbox bars are needed for
        warm-up) and must return per-period returns aligned to ``data.timeline`` (a sequence of
        the same length) or a mapping ``ts_ns -> return``.  Only returns at or after the seal
        start are kept; at least 2 are needed.  The attempt is recorded before ``evaluate``
        runs, so a crash inside it still spends the lockbox.

        A second open raises :class:`LockboxSpent`.  ``force=True`` runs and records it anyway
        and marks the study contaminated in every later report.
        """
        start = self.sealed_start_ns
        if start is None:
            raise StudyError("the study has no sealed lockbox; call seal() first")
        timeline = data.timeline
        if not timeline or timeline[-1] < start:
            raise StudyError("data has no bars at or after the lockbox start")
        digest = fingerprint(data.between(max(start, timeline[0]), timeline[-1]))
        cfg_hash = config_hash(config)
        with _connect(self._store) as conn, _transaction(conn):
            prior = conn.execute(
                "SELECT COUNT(*) FROM study_lockbox_events WHERE study = ?", (self.name,)
            ).fetchone()[0]
            if prior and not force:
                raise LockboxSpent(
                    f"the lockbox of study {self.name!r} was already opened; a second look is"
                    " not out-of-sample (force=True records it and contaminates the study)"
                )
            opened_at = _now()
            event = conn.execute(
                "INSERT INTO study_lockbox_events (study, opened_at, forced, status, start_ns,"
                " config_hash, data_hash) VALUES (?,?,?,?,?,?,?)",
                (self.name, opened_at, int(prior > 0), "claimed", start, cfg_hash, digest),
            ).lastrowid
        try:
            returns = _lockbox_returns(evaluate(data), timeline, start)
            sharpe, _, _ = _moments(returns)
        except BaseException as exc:
            with _connect(self._store) as conn:
                conn.execute(
                    "UPDATE study_lockbox_events SET status = 'failed', detail = ? WHERE id = ?",
                    (f"{type(exc).__name__}: {exc}"[:500], event),
                )
            raise
        with _connect(self._store) as conn:
            conn.execute(
                "UPDATE study_lockbox_events SET status = 'ok', sharpe = ?, n_obs = ? WHERE id = ?",
                (sharpe, len(returns), event),
            )
        return LockboxResult(
            sharpe=sharpe,
            annualized_sharpe=sharpe * math.sqrt(periods_per_year),
            n_obs=len(returns),
            config_hash=cfg_hash,
            opened_at=opened_at,
            data_hash=digest,
            start_ns=start,
            forced=prior > 0,
        )

    def _lockbox_state(self) -> dict[str, Any]:
        with _connect(self._store) as conn:
            study = self._study_row(conn)
            events = conn.execute(
                "SELECT * FROM study_lockbox_events WHERE study = ? ORDER BY id", (self.name,)
            ).fetchall()
            start = study["sealed_start_ns"]
            touching = after_open = unstamped = 0
            if start is not None:
                unstamped = conn.execute(
                    "SELECT COUNT(*) FROM study_trials WHERE study = ? AND last_ts_ns IS NULL",
                    (self.name,),
                ).fetchone()[0]
                touching = conn.execute(
                    "SELECT COUNT(*) FROM study_trials WHERE study = ? AND last_ts_ns >= ?",
                    (self.name, start),
                ).fetchone()[0]
            if events:
                after_open = conn.execute(
                    "SELECT COUNT(*) FROM study_trials WHERE study = ? AND created_at > ?",
                    (self.name, events[0]["opened_at"]),
                ).fetchone()[0]
        hashes = list(dict.fromkeys(e["data_hash"] for e in events))
        seen = study["lockbox_hash"]
        changed = len(hashes) > 1 or (seen is not None and any(h != seen for h in hashes))
        return {
            "sealed": start is not None,
            "sealed_start_ns": start,
            "sealed_start": None if start is None else _iso(start),
            "opened": len(events),
            "contaminated": any(e["forced"] for e in events),
            "data_hash_at_research": seen,
            "data_hash_at_open": hashes[0] if hashes else None,
            "data_changed": changed,
            "trials_touching_lockbox": touching,
            "trials_without_timestamps": unstamped,
            "trials_after_open": after_open,
            "events": [
                {
                    "opened_at": e["opened_at"],
                    "forced": bool(e["forced"]),
                    "status": e["status"],
                    "config_hash": e["config_hash"],
                    "data_hash": e["data_hash"],
                    "sharpe": e["sharpe"],
                    "n_obs": e["n_obs"],
                    "detail": e["detail"],
                }
                for e in events
            ],
        }

    # ------------------------------------------------------------------ report
    def report(self, *, seed: int = 0) -> StudyReport:
        """Deflate the best trial by the full search effort; see :class:`StudyReport`.

        DSR uses ``n_trials`` = every recorded trial and ``sr_variance`` = variance of the
        per-period Sharpe across them.  PBO runs CSCV on the largest group of trials sharing an
        identical timestamp grid (equal length when timestamps are absent); ``seed`` fixes the
        combination subset used when there are too many to enumerate.
        """
        trials = self.trials()
        with _connect(self._store) as conn:
            hypothesis = self._study_row(conn)["hypothesis"]
        lockbox = self._lockbox_state()
        n = len(trials)
        by_source: dict[str, int] = {}
        by_kind: dict[str, int] = {}
        for t in trials:
            by_source[t.source] = by_source.get(t.source, 0) + 1
            by_kind[t.kind] = by_kind.get(t.kind, 0) + 1
        notes = [
            "Only trials recorded in this study are counted, so n_trials is a lower bound and the"
            " deflation a floor."
        ]
        best_trial: Trial | None = max(trials, key=lambda t: t.sharpe, default=None)
        best = None
        dsr = emax = variance = None
        if best_trial is not None:
            best = best_trial.to_dict()
        if n >= 2:
            variance = statistics.variance([t.sharpe for t in trials])
            emax = analytics.expected_max_sharpe(n, variance)
        if best_trial is not None and n >= 2:
            dsr = analytics.deflated_sharpe_ratio(
                best_trial.sharpe, best_trial.n_obs, best_trial.skew, best_trial.kurtosis, n,
                variance or 0.0,
            )  # fmt: skip
        pbo, reason, detail = self._pbo(trials, seed)
        track = backtest_length = haircut = None
        if best_trial is not None:
            track, backtest_length, haircut = self._search_adjusted(best_trial, n, emax)
        snooping, snooping_reason = self._snooping(self._aligned(trials), seed)
        too_short = best_trial is None or best_trial.n_obs < MIN_OBS
        if n < 2 or too_short:
            verdict = "insufficient"
            notes.append(
                "Fewer than 2 trials: significance cannot be deflated."
                if n < 2
                else f"The best trial has fewer than {MIN_OBS} observations."
            )
        elif dsr is None or dsr < SIGNIFICANCE:
            verdict = "not_significant"
            notes.append(
                f"The best per-period Sharpe {best_trial.sharpe:.4f} does not clear the expected"
                f" maximum {emax:.4f} of {n} unskilled trials with confidence {SIGNIFICANCE:.2f}"
                f" (deflated probability {dsr if dsr is None else round(dsr, 4)})."
            )
        else:
            verdict = "significant"
            notes.append(
                f"After deflating for {n} trials the best Sharpe still clears the expected"
                f" maximum {emax:.4f} (probability {dsr:.4f})."
            )
        if len({t.config_hash for t in trials}) < n:
            notes.append("Some configs were recorded more than once; every repeat still counts.")
        if pbo is not None and pbo > 0.5:
            notes.append(
                f"PBO {pbo:.2f} > 0.5: the in-sample winner usually ranks below the median out of"
                " sample."
            )
        if pbo is None and reason:
            notes.append(f"PBO unavailable: {reason}.")
        notes.extend(_adjustment_notes(track, backtest_length, haircut, snooping))
        notes.extend(_lockbox_notes(lockbox))
        return StudyReport(
            name=self.name,
            hypothesis=hypothesis,
            n_trials=n,
            n_unique_configs=len({t.config_hash for t in trials}),
            by_source=by_source,
            by_kind=by_kind,
            best=best,
            deflated_sharpe=dsr,
            expected_max_sharpe=emax,
            sr_variance=variance,
            pbo=pbo,
            pbo_reason=reason,
            pbo_detail=detail,
            verdict=verdict,
            lockbox=lockbox,
            notes=notes,
            track_record=track,
            min_backtest_length=backtest_length,
            haircut_sharpe=haircut,
            snooping=snooping,
            snooping_reason=snooping_reason,
        )

    @staticmethod
    def _search_adjusted(
        best: Trial, n_trials: int, emax: float | None
    ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        """MinTRL, MinBTL and haircut Sharpe of the best trial for a search of ``n_trials``."""
        ppy = best.periods_per_year
        track = {
            "n_obs": best.n_obs,
            "min_trl_obs": analytics.min_track_record_length(
                best.sharpe, 0.0, best.skew, best.kurtosis, SIGNIFICANCE
            ),
            "min_trl_obs_deflated": None
            if emax is None
            else analytics.min_track_record_length(
                best.sharpe, emax, best.skew, best.kurtosis, SIGNIFICANCE
            ),
            "confidence": SIGNIFICANCE,
        }
        annualized = best.annualized_sharpe
        required = analytics.min_backtest_length(n_trials, annualized)
        backtest_length = {
            "n_trials": n_trials,
            "target_sharpe": annualized,
            "years_required": required,
            "years_available": best.n_obs / ppy,
        }
        haircut: dict[str, Any] = {
            "n_tests": n_trials,
            "periods_per_year": ppy,
            "annualization": math.sqrt(ppy),
        }
        for method in analytics.HAIRCUT_METHODS:
            haircut[method] = analytics.haircut_sharpe(
                best.sharpe, best.n_obs, n_trials, method=method
            )
        return track, backtest_length, haircut

    @staticmethod
    def _aligned(trials: Sequence[Trial]) -> list[Trial]:
        """The largest group of trials sharing one timestamp grid (equal length without)."""
        groups: dict[str, list[Trial]] = {}
        for t in trials:
            groups.setdefault(_grid_key(t.timestamps, t.n_obs), []).append(t)
        return max(groups.values(), key=len, default=[])

    @staticmethod
    def _snooping(aligned: Sequence[Trial], seed: int) -> tuple[dict[str, Any] | None, str | None]:
        if len(aligned) < 2:
            return None, "fewer than 2 trials share a timestamp grid (or length)"
        length = aligned[0].n_obs
        if length < MIN_OBS:
            return None, f"{length} aligned observations are too few (need {MIN_OBS})"
        if len(aligned) * length > _SNOOP_CELLS:
            return None, (
                f"{len(aligned)} trials x {length} observations is too large for the report;"
                " call vietquant.stats.snooping_tests directly"
            )
        result = snooping_tests(
            [t.returns for t in aligned], n_boot=_SNOOP_BOOT, seed=seed, size=1.0 - SIGNIFICANCE
        )
        detail = result.to_dict()
        detail["best_trial_seq"] = aligned[result.best_index].seq
        detail["n_aligned_trials"] = len(aligned)
        return detail, None

    @staticmethod
    def _pbo(
        trials: Sequence[Trial], seed: int
    ) -> tuple[float | None, str | None, dict[str, Any] | None]:
        aligned = Study._aligned(trials)
        if not trials:
            return None, "no trials", None
        if len(aligned) < 2:
            return None, "fewer than 2 trials share a timestamp grid (or length)", None
        length = aligned[0].n_obs
        splits = min(_MAX_SPLITS, (length // _MIN_BLOCK) // 2 * 2)
        if splits < 4:
            return None, f"{length} aligned observations are too few for CSCV (need 20)", None
        result = cscv(
            [t.returns for t in aligned],
            n_splits=splits,
            max_combinations=_PBO_COMBINATIONS,
            seed=seed,
        )
        detail = {
            "n_aligned_trials": len(aligned),
            "n_excluded_trials": len(trials) - len(aligned),
            "n_obs": length,
            "n_splits": result.n_splits,
            "n_combinations": result.n_combinations,
            "degradation": result.degradation,
        }
        return result.pbo, None, detail


# ---------------------------------------------------------------------- internals


def _infer_periods_per_year(timestamps: Sequence[int]) -> int:
    """Bars per year: 12/52/252 from the median spacing of daily-or-slower bars, the observed
    bars per calendar year for intraday bars; 252 when it cannot be told."""
    gaps = sorted(b - a for a, b in zip(timestamps, timestamps[1:], strict=False) if b > a)
    if not gaps:
        return 252
    median = gaps[len(gaps) // 2]
    day = 86_400 * 1_000_000_000
    if median >= 28 * day:
        return 12
    if median >= 5 * day:
        return 52
    if median >= day - 1:
        return 252
    span = timestamps[-1] - timestamps[0]
    if span >= 2 * day:
        # Intraday bars: count what the data really holds per calendar year.  Scaling a day of
        # 252 by 24 h / spacing would assume a round-the-clock market and overstate a session
        # market (e.g. 5 h of trading) several times, inflating every annualised Sharpe.
        return max(1, round((len(timestamps) - 1) * 365.25 * day / span))
    return max(1, round(252 * day / median))


def _lockbox_returns(
    raw: Sequence[float] | Mapping[int, float], timeline: Sequence[int], start: int
) -> list[float]:
    if isinstance(raw, Mapping):
        pairs = sorted((int(ts), float(r)) for ts, r in raw.items())
    else:
        values = list(raw)
        if len(values) != len(timeline):
            raise StudyError(
                f"evaluate returned {len(values)} returns for a timeline of {len(timeline)}; "
                "return one per data.timeline entry or a mapping ts_ns -> return"
            )
        pairs = [(ts, float(r)) for ts, r in zip(timeline, values, strict=True)]
    kept = [r for ts, r in pairs if ts >= start]
    if len(kept) < 2:
        raise StudyError("evaluate returned fewer than 2 returns inside the lockbox")
    if any(not math.isfinite(r) for r in kept):
        raise StudyError("lockbox returns must be finite")
    return kept


def _adjustment_notes(
    track: Mapping[str, Any] | None,
    length: Mapping[str, Any] | None,
    haircut: Mapping[str, Any] | None,
    snooping: Mapping[str, Any] | None,
) -> list[str]:
    notes: list[str] = []
    confidence = f"{SIGNIFICANCE:.0%}"
    if track is not None:
        needed = track["min_trl_obs"]
        if needed is None:
            notes.append("MinTRL: the best Sharpe is not positive; no track record is long enough.")
        elif track["n_obs"] < needed:
            notes.append(
                f"MinTRL: the best trial has {track['n_obs']} observations but needs {needed} for"
                f" {confidence} confidence that its Sharpe is above zero (before deflating)."
            )
    if length is not None and length["years_required"] is not None:
        if length["years_available"] < length["years_required"]:
            trials, years = length["n_trials"], length["years_required"]
            notes.append(
                f"MinBTL: {trials} trials need {years:.1f} years of data before an annualised"
                f" Sharpe of {length['target_sharpe']:.2f} stops being expected from noise; the"
                f" best trial has {length['years_available']:.1f}."
            )
    if haircut is not None:
        bhy, ann = haircut["bhy"], haircut["annualization"]
        if bhy["haircut"] is not None and bhy["haircut"] > 0.0:
            notes.append(
                f"Haircut Sharpe (Harvey-Liu, BHY, {haircut['n_tests']} tests): annualised"
                f" {bhy['sharpe'] * ann:.3f} becomes {bhy['adjusted_sharpe'] * ann:.3f}"
                f" ({bhy['haircut']:.0%} haircut)."
            )
    if snooping is not None:
        p, k = snooping["spa_pvalues"]["consistent"], snooping["n_models"]
        if p >= 1.0 - SIGNIFICANCE:
            notes.append(
                f"SPA (Hansen) p = {p:.3f}: the best of {k} aligned trials is not significantly"
                f" better than zero after the search"
                f" (Reality Check p = {snooping['rc_pvalue']:.3f})."
            )
        else:
            notes.append(
                f"SPA (Hansen) p = {p:.3f}; Romano-Wolf StepM finds {len(snooping['superior'])} of"
                f" {k} aligned trials superior to zero at the family-wise level"
                f" {1.0 - SIGNIFICANCE:.2f}."
            )
    return notes


def _lockbox_notes(box: Mapping[str, Any]) -> list[str]:
    notes: list[str] = []
    if not box["sealed"]:
        notes.append("No lockbox is sealed: nothing separates tuning data from the final test.")
        return notes
    if box["contaminated"]:
        notes.append(
            "CONTAMINATED: the lockbox was opened more than once; its result is no longer"
            " out-of-sample."
        )
    if box["data_changed"]:
        notes.append("The lockbox data changed between research and opening (fingerprints differ).")
    if box["trials_touching_lockbox"]:
        notes.append(
            f"{box['trials_touching_lockbox']} trial(s) include returns at or after the lockbox"
            " start, so the lockbox was not unseen for them."
        )
    if box["trials_without_timestamps"]:
        notes.append(
            f"{box['trials_without_timestamps']} trial(s) carry no timestamps, so whether they"
            " touched the lockbox period cannot be verified."
        )
    if box["trials_after_open"]:
        notes.append(
            f"{box['trials_after_open']} trial(s) were recorded after the lockbox was first"
            " opened and may be informed by it."
        )
    return notes
