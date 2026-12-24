"""Search accounting: count every trial, deflate the significance, open the lockbox once.

A reported Sharpe ratio is the maximum over everything its author tried.  A :class:`Study` is a
named, persistent ledger of those attempts: every backtest, sweep point, ML or RL run and agent
iteration is recorded as a :class:`Trial` (its per-period return series plus a config hash), so
:meth:`Study.report` can deflate the best result by the *recorded* search effort -- the Deflated
Sharpe Ratio of Bailey & López de Prado (2014) with ``n_trials`` = every recorded trial and the
Sharpe variance measured across them, and the Probability of Backtest Overfitting of Bailey,
Borwein, López de Prado & Zhu (2017) over the trials that share a timeline.

A sealed **lockbox** (:meth:`Study.seal`) is the final segment of the data.
:meth:`Study.research_view` hides it; :meth:`Study.open_lockbox` evaluates on it exactly once.  A
second open raises :class:`LockboxSpent`; ``force=True`` opens it again but marks the study
contaminated in every later report.

Limits, stated plainly.  The ledger counts what is *recorded*: a trial that never reached the
study is invisible. DSR and PBO assume comparable attempts at the same question. Correlated
trials affect both the trial count and the estimated variance: adding repeats need not make
DSR more conservative. The lockbox is a bookkeeping contract, not a sandbox: it
cannot stop a researcher who reads the final bars through another path -- it makes the
violation recorded and visible.

Storage is SQLite in the experiment database (:func:`vietquant.experiments.registry.default_path`)
using the same connection settings as :class:`~vietquant.experiments.ExperimentStore`, so it is
safe across threads and processes.  Return series are stored as packed little-endian float64.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import operator
import statistics
import sys
from array import array
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from vietquant import analytics
from vietquant.core.spec import MAX_PATH_CHARS, _object, _text
from vietquant.data.bars import MarketData
from vietquant.experiments.registry import (
    ExperimentStore,
    canonical_json,
    code_version,
    config_hash,
    fingerprint,
)
from vietquant.stats.distributions import chi2_sf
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
    "serial_correlation",
]

KINDS = ("backtest", "sweep", "ml", "rl", "agent", "custom")
# Codes of ``StudyReport.eligibility_reasons``, in the order they are reported.  Research Cards
# and the dashboards have a sentence for each, in English and Vietnamese.
BLOCKING_REASONS = (
    "contaminated",
    "touching_lockbox",
    "after_open",
    "lockbox_data_changed",
    "lockbox_reused",
    "lockbox_incomplete",
    "late_seal",
    "ledger_gap",
    "mixed_clocks_or_bases",
)
LIMITING_REASONS = (
    "unsealed",
    "unknown_seal_order",
    "lockbox_reuse_unknown",
    "unstamped",
    "unknown_basis",
    "incomplete_cohort",
    "insufficient",
    "repeated_configs",
    "high_pbo",
    "pbo_unavailable",
    "low_trial_dispersion",
    "seen_in_other_study",
)
SIGNIFICANCE = 0.95  # DSR probability needed for the "significant" verdict
MIN_OBS = 20  # shorter series cannot support any verdict
_MIN_BLOCK = 5  # observations per CSCV block
_MAX_SPLITS = 16
_PBO_COMBINATIONS = 500  # seeded subset of combinations; keeps hundreds of trials tractable
_SNOOP_BOOT = 500  # stationary-bootstrap draws of the Reality Check / SPA / StepM
_SNOOP_CELLS = 400_000  # trials x observations above which the snooping tests are skipped
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# Lockbox return samples (see _lockbox_sample): every lockbox bar of a symbol, at most 256, chosen
# by a hash of the timestamp so that overlapping lockboxes sample the same bars.
_SAMPLE_SHARE = 1.0
_SAMPLE_BARS = 256
_SAMPLE_MIN_SHARED = 8  # sampled bars two samples of a symbol must share to be compared
_SAMPLE_OTHER = 0.7  # best lag -1/0/+1 correlation below which a symbol holds other data
_SAMPLE_RENAMED = 0.95  # ... at or above which a symbol under another name holds the same data
_SAMPLE_OFFSET = 5  # nonzero returns equal at one constant time offset that show the same data
_RENAME_PAIRS = 400  # symbol pairs up to which every pair is compared for a renamed ticker
_REASONS_KEPT = 3  # reuse reasons kept per other study (with their count)
_DISPERSION_WORK = 8_000_000  # multiply-adds spent on the trials' return correlations
_COHORT_GAP_RATIO = 2.5  # stamped trials whose average bar gaps differ less than this compare

_SCHEMA = """
CREATE TABLE IF NOT EXISTS studies (
    name TEXT PRIMARY KEY,
    hypothesis TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    sealed_start_ns INTEGER,
    lockbox_hash TEXT,
    sealed_after INTEGER,
    last_seq INTEGER NOT NULL DEFAULT 0,
    lockbox_symbols TEXT,
    lockbox_first_ns INTEGER,
    lockbox_last_ns INTEGER,
    lockbox_sample TEXT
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
    risk_free BLOB,
    n_obs INTEGER NOT NULL,
    sharpe REAL NOT NULL,
    skew REAL NOT NULL,
    kurtosis REAL NOT NULL,
    grid TEXT NOT NULL,
    last_ts_ns INTEGER,
    returns BLOB NOT NULL,
    timestamps BLOB,
    created_at TEXT NOT NULL,
    code_version TEXT,
    data_fingerprint TEXT,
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
    detail TEXT NOT NULL DEFAULT '',
    symbols TEXT,
    first_ns INTEGER,
    last_ns INTEGER,
    sample TEXT
);
CREATE INDEX IF NOT EXISTS study_lockbox_by_hash ON study_lockbox_events(data_hash);
"""
# Columns added after the first release; older ledgers get them as NULL on open.
_ADDED_COLUMNS = {
    "study_trials": ("risk_free BLOB", "code_version TEXT", "data_fingerprint TEXT"),
    "studies": (
        "lockbox_symbols TEXT",
        "lockbox_first_ns INTEGER",
        "lockbox_last_ns INTEGER",
        "lockbox_sample TEXT",
        "lockbox_hash_v0_4 TEXT",
    ),
    "study_lockbox_events": (
        "symbols TEXT",
        "first_ns INTEGER",
        "last_ns INTEGER",
        "sample TEXT",
        "data_hash_v0_4 TEXT",
    ),
}


class StudyError(ValueError):
    """Invalid study operation (unknown study, bad series, sealing conflict, ...)."""


class LockboxSpent(StudyError):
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


def _check_clock(periods_per_year: int) -> None:
    if type(periods_per_year) is not int or periods_per_year < 1:
        raise StudyError("periods_per_year must be a positive int")


def _bar_clock(stamps: Sequence[int]) -> int:
    """Periods a year of the bars' own spacing, as
    :func:`vietquant.analytics.infer_periods_per_year` gives them (365 for daily bars on all
    seven days), without a warning: a report reads stamps that were checked when recorded."""
    return analytics.resolve_periods_per_year(stamps, synthetic=False).periods_per_year


def _spacing(stamps: Sequence[int]) -> str:
    """Bar spacing of strictly increasing ``stamps``, as :func:`_cohorts` groups trials.

    Bars about a day apart are ``"daily"`` whether they fall on weekdays only or on all seven
    days; intraday bars are their median gap (``"300s"`` for 5-minute bars); longer bars are the
    periods a year of :func:`_bar_clock` (``"52/year"`` weekly).
    """
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:], strict=False))
    if not gaps:
        return "unknown"
    median, day = gaps[len(gaps) // 2], 86_400_000_000_000
    if 2 * median >= 3 * day:
        return f"{_bar_clock(stamps)}/year"
    if median >= day - 1:
        return "daily"
    return f"{median / 1e9:g}s"


def _moments(values: Sequence[float]) -> tuple[float, float, float]:
    """Per-period Sharpe (mean / sample std), skewness and non-excess kurtosis, from
    :mod:`vietquant.analytics`.  The trial table stores numbers, so a flat series (or one too
    short for a moment) is stored as the normal-flat values ``0.0, 0.0, 3.0``."""
    sharpe = analytics.sharpe_ratio(values, 1)
    if sharpe is None:
        return 0.0, 0.0, 3.0
    skew, kurt = analytics.skewness(values), analytics.kurtosis(values)
    return sharpe, 0.0 if skew is None else skew, 3.0 if kurt is None else kurt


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
    ``code_version`` is :func:`vietquant.experiments.code_version` of the recording process and
    ``data_fingerprint`` the caller's fingerprint of the input data; both are ``None`` on trials
    recorded before they were stored, and ``data_fingerprint`` when the caller gave none.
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
    # None is an older ledger with no recorded convention, never evidence of a zero rate.
    risk_free: float | tuple[float, ...] | None = None
    code_version: str | None = None
    data_fingerprint: str | None = None

    @property
    def return_basis(self) -> str:
        if self.risk_free is None:
            return "unknown"
        return analytics._sharpe_basis(self.risk_free)

    @property
    def statistical_returns(self) -> Sequence[float]:
        if self.risk_free is None:
            raise StudyError("trial has no recorded risk-free basis")
        return analytics._excess_over(self.returns, self.risk_free, self.periods_per_year)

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
            "return_basis": self.return_basis,
            "risk_free": self.risk_free if not isinstance(self.risk_free, tuple) else None,
            "n_obs": self.n_obs,
            "sharpe": self.sharpe,
            "annualized_sharpe": self.annualized_sharpe,
            "skew": self.skew,
            "kurtosis": self.kurtosis,
            "has_timestamps": self.timestamps is not None,
            "created_at": self.created_at,
            "code_version": self.code_version,
            "data_fingerprint": self.data_fingerprint,
        }
        if returns:
            out["returns"] = list(self.returns)
            if isinstance(self.risk_free, tuple):
                out["risk_free_series"] = list(self.risk_free)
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
    periods_per_year: int = 252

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
                "periods_per_year": self.periods_per_year,
                "return_basis": "raw",
            }
        )  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class StudyReport:
    """Search-adjusted verdict on a study; :meth:`to_dict` is JSON-safe.

    ``eligibility`` qualifies the numeric diagnostic: ``blocked`` for known breaches,
    ``limited`` for missing evidence or conflicting diagnostics, ``eligible_within_record``
    otherwise. It never certifies an exhaustive ledger or independent replication.
    Unknown or mixed return conventions preclude a pooled winner and statistical verdict.
    ``cohorts`` are the groups of comparable trials (see :func:`_cohorts`); with one cohort its
    ``periods_per_year`` annualises the best trial.  ``lockbox["reuse_reasons"]`` names, per
    other study, why its opened lockbox counts as this one (see :func:`_reuse_reasons`).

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
    Check, Hansen's SPA and Romano-Wolf StepM of the aligned trials against zero or the
    ``benchmark`` given to :meth:`Study.report`, or ``None`` with ``snooping_reason``).
    ``pbo_detail`` holds ``pbo_se`` (Monte Carlo standard error from the sampled combinations)
    and ``prob_oos_loss`` (share of combinations whose in-sample winner loses out of sample).

    ``serial_correlation`` is the best trial's lag-1 autocorrelation (``lag1``) and the ``rho``
    used (see :func:`serial_correlation`); when ``rho`` is nonzero ``deflated_sharpe`` is the
    lower of ``deflated_sharpe_iid`` and ``deflated_sharpe_adjusted``.  ``trial_dispersion``
    compares the variance of the trials' Sharpe ratios with that of unskilled trials with the
    same return correlations (see :func:`_dispersion`) and gives ``deflated_sharpe_at_floor``;
    a low spread adds the limit ``low_trial_dispersion`` but does not change
    ``deflated_sharpe``.  ``seen_elsewhere`` counts trials recorded earlier with the same config
    hash and timestamp grid on the same data (equal data fingerprints, or identical returns that
    are not constant) in other studies (limit ``seen_in_other_study``).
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
    eligibility: str = "limited"
    eligibility_reasons: tuple[str, ...] = ()
    cohorts: list[dict[str, Any]] = field(default_factory=list)
    serial_correlation: dict[str, Any] | None = None
    trial_dispersion: dict[str, Any] | None = None
    seen_elsewhere: dict[str, Any] = field(default_factory=lambda: {"n_trials": 0, "studies": {}})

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
                "eligibility": self.eligibility,
                "eligibility_reasons": self.eligibility_reasons,
                "cohorts": self.cohorts,
                "verdict": self.verdict,
                "lockbox": self.lockbox,
                "notes": self.notes,
                "track_record": self.track_record,
                "min_backtest_length": self.min_backtest_length,
                "haircut_sharpe": self.haircut_sharpe,
                "snooping": self.snooping,
                "snooping_reason": self.snooping_reason,
                "serial_correlation": self.serial_correlation,
                "trial_dispersion": self.trial_dispersion,
                "seen_elsewhere": self.seen_elsewhere,
            }
        )

    def format(self) -> str:
        """Plain-text rendering for terminals."""
        lines = [f"study {self.name}: {self.eligibility.upper()}"]
        if self.eligibility_reasons:
            lines.append("  reasons: " + ", ".join(self.eligibility_reasons))
        lines.append(f"  DSR diagnostic only: {self.verdict.upper()}")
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
                f" ({self.best['return_basis']}, {self.best['periods_per_year']}/year)"
            )
        if not self.best and self.cohorts:
            lines.append(
                "  no pooled winner: "
                + "; ".join(
                    f"{c['n_trials']} x {c['return_basis']} at {c['periods_per_year']}/year"
                    for c in self.cohorts
                )
            )
        if self.deflated_sharpe is not None:
            lines.append(
                f"  deflated Sharpe probability: {self.deflated_sharpe:.4f}"
                f"  (expected max per-period SR of {self.n_trials} unskilled trials:"
                f" {self.expected_max_sharpe:.4f})"
            )
        serial = self.serial_correlation
        if serial is not None and serial["rho"] and serial["deflated_sharpe_iid"] is not None:
            lines.append(
                f"    lag-1 autocorrelation {serial['lag1']:.3f}: with it"
                f" {_prob(serial['deflated_sharpe_adjusted'])}, independent returns"
                f" {_prob(serial['deflated_sharpe_iid'])}; the lower is judged"
            )
        spread = self.trial_dispersion
        if spread is not None and spread["low"]:
            lines.append(
                f"    trial Sharpe variance {spread['sr_variance']:.3g} is below the"
                f" {spread['noise_variance']:.3g} expected of unskilled trials; at the expected"
                f" spread {_prob(spread['deflated_sharpe_at_floor'])}"
            )
        lines.append(_pbo_line(self.pbo, self.pbo_reason, self.pbo_detail))
        if self.snooping:
            spa = self.snooping["spa_pvalues"]["consistent"]
            against = "the benchmark" if self.snooping["benchmark"] == "series" else "zero"
            lines.append(
                f"  SPA p {spa:.3f}, Reality Check p {self.snooping['rc_pvalue']:.3f},"
                f" StepM superior {len(self.snooping['superior'])} of {self.snooping['n_models']}"
                f" (against {against})"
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
    with store._connect() as conn:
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


def _upgrade_ledger(conn: Any) -> None:
    """Run under the writer lock. Preserve unknown data in existing ledgers as NULL.

    Only :meth:`Study.open` upgrades, so listing an older ledger never writes to it."""
    for table, columns in _ADDED_COLUMNS.items():
        have = {c[1] for c in conn.execute(f"PRAGMA table_info({table})")}
        for column in columns:
            if column.split()[0] not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS study_trials_by_config ON study_trials(config_hash, grid)"
    )
    if not any(c[1] == "last_seq" for c in conn.execute("PRAGMA table_info(studies)")):
        conn.execute("ALTER TABLE studies ADD COLUMN sealed_after INTEGER")
        conn.execute("ALTER TABLE studies ADD COLUMN last_seq INTEGER NOT NULL DEFAULT 0")
        conn.execute(
            "UPDATE studies SET last_seq = (SELECT COALESCE(MAX(seq),0) FROM study_trials"
            " WHERE study = studies.name)"
        )


def _trial_from_row(row: Any, *, with_returns: bool = True) -> Trial:
    returns = tuple(_unpack(row["returns"], "d")) if with_returns else ()
    stamps = row["timestamps"]
    basis = row["risk_free"]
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
        risk_free=tuple(_unpack(basis, "d")) if isinstance(basis, bytes) else basis,
        n_obs=row["n_obs"],
        sharpe=row["sharpe"],
        skew=row["skew"],
        kurtosis=row["kurtosis"],
        created_at=row["created_at"],
        code_version=row["code_version"],
        data_fingerprint=row["data_fingerprint"],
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
            _upgrade_ledger(conn)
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

    @classmethod
    def from_config(cls, value: object, base_dir: Path | None = None) -> Study:
        """The study named by a config ``study`` value: a name, or
        ``{"name": ..., "path": ..., "hypothesis": ...}`` (``path`` relative to ``base_dir``).

        Raises :class:`~vietquant.core.spec.LabConfigError` on a malformed value.
        """
        if isinstance(value, str):
            value = {"name": value}
        value = _object(value, "study", required={"name"}, optional={"path", "hypothesis"})
        path = value.get("path")
        if path is not None:
            path = Path(_text(path, "study.path", limit=MAX_PATH_CHARS))
            if base_dir is not None and not path.is_absolute():
                path = base_dir / path
        return cls.open(
            _text(value["name"], "study.name"),
            path=path,
            hypothesis=_text(value.get("hypothesis"), "study.hypothesis"),
        )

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
        periods_per_year: int | None,
        timestamps: Sequence[int] | None,
        risk_free: float | Sequence[float],
        data_fingerprint: str | None,
    ) -> dict[str, Any]:
        if kind not in KINDS:
            raise StudyError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
        if data_fingerprint is not None and (
            not isinstance(data_fingerprint, str) or not data_fingerprint
        ):
            raise StudyError("data_fingerprint must be a non-empty string or None")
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
        if periods_per_year is None:
            # a bare series cannot say if bars on all seven days are real: 252 with a warning
            clock = analytics.resolve_periods_per_year(stamps or ())
            periods_per_year = analytics.warn_annualization(clock, stacklevel=3)
        _check_clock(periods_per_year)
        try:
            excess = analytics._excess_over(values, risk_free, periods_per_year)
        except (TypeError, ValueError) as exc:
            raise StudyError(f"invalid risk_free: {exc}") from None
        sharpe, skew, kurt = _moments(excess)
        return {
            "kind": kind,
            "source": str(source),
            "label": str(label),
            "config_hash": config_hash(config),
            "config": canonical_json(config),
            "ppy": periods_per_year,
            "risk_free": float(risk_free)
            if isinstance(risk_free, int | float)
            else _pack(risk_free, "d"),
            "n_obs": len(values),
            "sharpe": sharpe,
            "skew": skew,
            "kurt": kurt,
            "grid": _grid_key(stamps, len(values)),
            "last_ts": None if stamps is None else stamps[-1],
            "returns": _pack(values, "d"),
            "timestamps": None if stamps is None else _pack(stamps, "q"),
            "code_version": code_version(),
            "data_fingerprint": data_fingerprint,
        }

    def _insert(self, conn: Any, row: dict[str, Any]) -> int:
        # Retain a high-water mark even when trailing rows disappear. Older writers may
        # also have appended rows without updating it. This is not a tamper-proof ledger.
        seq = conn.execute(
            "SELECT MAX(last_seq, (SELECT COALESCE(MAX(seq),0) FROM study_trials WHERE study=?))"
            " + 1 FROM studies WHERE name=?",
            (self.name, self.name),
        ).fetchone()[0]
        conn.execute("UPDATE studies SET last_seq=? WHERE name=?", (seq, self.name))
        cur = conn.execute(
            "INSERT INTO study_trials (study, seq, kind, source, label, config_hash, config,"
            " periods_per_year, n_obs, sharpe, skew, kurtosis, grid, last_ts_ns, returns,"
            " timestamps, created_at, risk_free, code_version, data_fingerprint)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.name, seq, row["kind"], row["source"], row["label"], row["config_hash"],
                row["config"], row["ppy"], row["n_obs"], row["sharpe"], row["skew"], row["kurt"],
                row["grid"], row["last_ts"], row["returns"], row["timestamps"],
                _now(), row["risk_free"], row["code_version"], row["data_fingerprint"],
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
        periods_per_year: int | None = None,
        timestamps: Sequence[int] | None = None,
        risk_free: float | Sequence[float] = 0.0,
        data_fingerprint: str | None = None,
    ) -> Trial:
        """Record one trial from its per-period simple returns and return it.

        ``config`` is anything JSON-serialisable that identifies the attempt (it is hashed with
        :func:`vietquant.experiments.config_hash`).  ``timestamps`` (strictly increasing ts_ns,
        one per return) let PBO align this trial with others and let the report notice trials
        that touched the lockbox period.  Every call counts: recording the same config twice is
        two trials.
        Unless supplied, ``periods_per_year`` follows the spacing of ``timestamps``
        (:func:`vietquant.analytics.resolve_periods_per_year`: 52 for weekly bars, 252 for daily
        ones) and is 252 without them; daily bars on all seven days also give 252, with
        :data:`vietquant.analytics.SEVEN_DAY_WARNING` as a ``UserWarning``: pass 365 for a
        market that never closes.
        Pass unadjusted returns. Sharpe and statistical tests subtract ``risk_free`` (annual
        scalar divided by periods per year, or one simple return per period).
        ``data_fingerprint`` (for example :func:`vietquant.experiments.fingerprint` of the bars)
        is stored with the trial next to the code version of this process.
        """
        prepared = self._prepare(
            returns,
            config=config,
            kind=kind,
            source=source,
            label=label,
            periods_per_year=periods_per_year,
            timestamps=timestamps,
            risk_free=risk_free,
            data_fingerprint=data_fingerprint,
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
            "periods_per_year": None,
            "timestamps": None,
            "risk_free": 0.0,
            "data_fingerprint": None,
        }
        unknown = set(args) - set(defaults)
        if unknown:
            raise StudyError(f"unknown trial fields {sorted(unknown)}")
        return {**defaults, **args}

    def record_backtest(
        self,
        result: Any,
        *,
        config: object,
        source: str = "user",
        label: str = "",
        periods_per_year: int | None = None,
        risk_free: float | Sequence[float] = 0.0,
        data_fingerprint: str | None = None,
    ) -> Trial:
        """Record a :class:`~vietquant.backtest.BacktestResult` as a ``backtest`` trial.

        Returns are the per-period simple returns of ``result.equity``, stamped with the
        result's timestamps; deposits and withdrawals are excluded. Unless supplied, the clock
        follows the timestamps as in :meth:`record`: a result cannot tell real daily bars on all
        seven days from synthetic ones, so they give 252 with a ``UserWarning``.
        """
        if any(getattr(result, "flows", ())):
            returns, stamps = result.returns(), result.timestamps[1:]
        else:
            returns, stamps = equity_returns(result.equity, result.timestamps)
        if periods_per_year is None:
            clock = analytics.resolve_periods_per_year(result.timestamps)
            periods_per_year = analytics.warn_annualization(clock, stacklevel=2)
        return self.record(
            returns,
            config=config,
            kind="backtest",
            source=source,
            label=label,
            periods_per_year=periods_per_year,
            risk_free=risk_free,
            timestamps=stamps,
            data_fingerprint=data_fingerprint,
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
                "UPDATE studies SET sealed_start_ns = ?, sealed_after = last_seq,"
                " lockbox_hash = NULL WHERE name = ?",
                (value, self.name),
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
        self._note_lockbox_hash(data, start, upgrade_only=False)
        if timeline[-1] < start:
            return data
        return data.between(timeline[0], start - 1)

    def _note_lockbox_hash(self, data: MarketData, start: int, *, upgrade_only: bool) -> None:
        """Record the fingerprint, span and sample of the lockbox bars of ``data``.

        A hash stored without symbols was written by VietQuant 0.4.0 or earlier in its own form
        (:func:`_fingerprint_v0_4`).  When the bars still give that hash it is replaced by the
        current record; otherwise it stays, and opening the lockbox reports changed data.
        ``upgrade_only`` touches only such a hash."""
        if data.timeline[-1] < start:
            return
        with _connect(self._store) as conn:
            row = self._study_row(conn)
        stored = row["lockbox_hash"]
        if row["lockbox_symbols"] is not None or (stored is None and upgrade_only):
            return
        lockbox = data.between(start, data.timeline[-1])
        legacy = _fingerprint_v0_4(lockbox)
        if stored is not None and stored != legacy:
            return
        symbols, first, last = _lockbox_span(data, start)
        record = (fingerprint(lockbox), symbols, first, last, _lockbox_sample(data, start), legacy)
        with _connect(self._store) as conn:
            conn.execute(
                "UPDATE studies SET lockbox_hash = ?, lockbox_symbols = ?, lockbox_first_ns = ?,"
                " lockbox_last_ns = ?, lockbox_sample = ?, lockbox_hash_v0_4 = ?"
                " WHERE name = ? AND lockbox_hash IS ?",
                (*record, self.name, stored),
            )

    def open_lockbox(
        self,
        data: MarketData,
        evaluate: Callable[[MarketData], Sequence[float] | Mapping[int, float]],
        *,
        config: object,
        force: bool = False,
        periods_per_year: int | None = None,
    ) -> LockboxResult:
        """Evaluate the one frozen ``config`` on the sealed segment; allowed once.

        ``evaluate(full_data)`` receives the FULL ``data`` (the pre-lockbox bars are needed for
        warm-up) and must return per-period returns aligned to ``data.timeline`` (a sequence of
        the same length) or a mapping ``ts_ns -> return``.  Only returns at or after the seal
        start are kept; at least 2 are needed.  The attempt is recorded before ``evaluate``
        runs, so a crash inside it still spends the lockbox.

        A second open raises :class:`LockboxSpent`.  ``force=True`` runs and records it anyway
        and marks the study contaminated in every later report.

        Unless supplied, the annualised Sharpe uses the clock of the bars' own spacing.  On daily
        bars the clock the recorded trials share (252 or 365) settles which year they have, so
        that it compares with theirs; a clock of trials on other bars is not used.  Daily bars on
        all seven days and no such trials give 252 with a ``UserWarning``.
        """
        if periods_per_year is None:
            shared = self._shared_clock()
            daily = _spacing(data.timeline) == "daily"
            if shared is not None and daily and shared in (252, 365):
                periods_per_year = shared
            else:
                clock = analytics.resolve_periods_per_year(data.timeline)
                periods_per_year = analytics.warn_annualization(clock, stacklevel=2)
        _check_clock(periods_per_year)
        start = self.sealed_start_ns
        if start is None:
            raise StudyError("the study has no sealed lockbox; call seal() first")
        timeline = data.timeline
        if not timeline or timeline[-1] < start:
            raise StudyError("data has no bars at or after the lockbox start")
        self._note_lockbox_hash(data, start, upgrade_only=True)
        lockbox = data.between(max(start, timeline[0]), timeline[-1])
        digest, legacy = fingerprint(lockbox), _fingerprint_v0_4(lockbox)
        symbols, first, last = _lockbox_span(data, start)
        sample = _lockbox_sample(data, start)
        cfg_hash = config_hash(config)
        with _connect(self._store) as conn, _transaction(conn):
            if self._study_row(conn)["sealed_start_ns"] != start:
                raise StudyError("lockbox seal changed before it could be claimed")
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
                " config_hash, data_hash, symbols, first_ns, last_ns, sample, data_hash_v0_4)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    self.name, opened_at, int(prior > 0), "claimed", start, cfg_hash, digest,
                    symbols, first, last, sample, legacy,
                ),
            ).lastrowid  # fmt: skip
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
            periods_per_year=periods_per_year,
        )

    def _shared_clock(self) -> int | None:
        """The periods per year of the recorded trials when they all have the same."""
        with _connect(self._store) as conn:
            rows = conn.execute(
                "SELECT DISTINCT periods_per_year FROM study_trials WHERE study = ? LIMIT 2",
                (self.name,),
            ).fetchall()
        return int(rows[0][0]) if len(rows) == 1 else None

    def _lockbox_state(self, conn: Any, study: Any, trials: Sequence[Trial]) -> dict[str, Any]:
        events = conn.execute(
            "SELECT * FROM study_lockbox_events WHERE study = ? ORDER BY id", (self.name,)
        ).fetchall()
        start = study["sealed_start_ns"]
        touching = (
            sum(t.timestamps is not None and t.timestamps[-1] >= start for t in trials)
            if start is not None
            else 0
        )
        unstamped = sum(t.timestamps is None for t in trials)
        after_open = sum(t.created_at >= events[0]["opened_at"] for t in trials) if events else 0
        hashes = list(dict.fromkeys(e["data_hash"] for e in events))
        seen = study["lockbox_hash"]
        changed = len(hashes) > 1 or (seen is not None and any(h != seen for h in hashes))
        # Reopening the lockbox bars under another study name isn't fresh out-of-sample
        # evidence, also when the window is shifted, one bar longer, stamped a bar later, of
        # another bar size or re-adjusted, or when a ticker was renamed (see _reuse_reasons).
        mine = [_event_span(e) for e in events]
        if seen is not None and study["lockbox_symbols"] is not None:
            mine.append(
                (
                    frozenset(json.loads(study["lockbox_symbols"])),
                    study["lockbox_first_ns"],
                    study["lockbox_last_ns"],
                    _read_sample(study["lockbox_sample"]),
                )
            )
        # digests of this lockbox in the current form and in that of VietQuant 0.4.0, so that
        # an opening recorded by either version of exactly these bars is recognised
        digests = {seen, study["lockbox_hash_v0_4"]}
        digests.update(h for e in events for h in (e["data_hash"], e["data_hash_v0_4"]))
        digests.discard(None)
        reuse: dict[str, list[str]] = {}
        unknown: set[str] = set()
        for other in conn.execute(
            "SELECT study, opened_at, start_ns, data_hash, data_hash_v0_4, symbols, first_ns,"
            " last_ns, sample FROM study_lockbox_events WHERE study <> ? ORDER BY id",
            (self.name,),
        ):
            span = _event_span(other)
            same = other["data_hash"] in digests or other["data_hash_v0_4"] in digests
            reasons = _reuse_reasons(mine, span, same)
            if reasons:
                known = reuse.setdefault(other["study"], [])
                known.extend(r for r in reasons if r not in known)
            elif _reuse_unknown(mine, span):
                unknown.add(other["study"])
        return {
            "sealed": start is not None,
            "sealed_start_ns": start,
            "sealed_after_trials": study["sealed_after"],
            "used_in_other_study": bool(reuse),
            "reused_with": sorted(reuse),
            "reuse_reasons": {name: reuse[name][:_REASONS_KEPT] for name in sorted(reuse)},
            "reuse_reason_counts": {name: len(reuse[name]) for name in sorted(reuse)},
            "reuse_unknown": sorted(unknown - reuse.keys()),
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
    def report(
        self,
        *,
        seed: int = 0,
        include_snooping: bool = True,
        benchmark: Mapping[int, float] | Sequence[float] | None = None,
    ) -> StudyReport:
        """Deflate the best trial by the full search effort; see :class:`StudyReport`.

        DSR uses ``n_trials`` = every recorded trial and ``sr_variance`` = variance of the
        per-period Sharpe across them.  PBO runs CSCV on the largest group of trials sharing an
        identical timestamp grid (equal length when timestamps are absent); ``seed`` fixes the
        combination subset used when there are too many to enumerate.
        ``include_snooping=False`` omits only the additional bootstrap tests, not CSCV,
        the deflated Sharpe, trial accounting or eligibility.

        ``benchmark`` makes the Reality Check, SPA and StepM test the trials' unadjusted returns
        in excess of it instead of the excess over the risk-free hurdle against zero: a mapping
        ``ts_ns -> return`` covering every timestamp of the aligned trials, or (for trials
        recorded without timestamps) a sequence of one return per observation.  A long-only
        strategy beats zero on market exposure alone; a market benchmark tests the part that
        is not.  DSR, PBO and eligibility do not use it.
        """
        # The statistical sample and the eligibility decision must see the same commit.
        with _connect(self._store) as conn:
            conn.execute("BEGIN")
            study = self._study_row(conn)
            hypothesis = study["hypothesis"]
            trials = [
                _trial_from_row(r)
                for r in conn.execute(
                    "SELECT * FROM study_trials WHERE study = ? ORDER BY seq", (self.name,)
                )
            ]
            lockbox = self._lockbox_state(conn, study, trials)
            seen_elsewhere = self._seen_elsewhere(conn)
        gap = study["last_seq"] != len(trials) or any(t.seq != i for i, t in enumerate(trials, 1))
        n = len(trials)
        by_source: dict[str, int] = {}
        by_kind: dict[str, int] = {}
        for t in trials:
            by_source[t.source] = by_source.get(t.source, 0) + 1
            by_kind[t.kind] = by_kind.get(t.kind, 0) + 1
        notes = ["Only recorded trials count. Completeness and independence are not verified."]
        if gap:
            notes.append("A trial sequence gap or count mismatch indicates missing ledger rows.")
        cohorts = _cohorts(trials)
        comparable = len(cohorts) == 1 and cohorts[0]["return_basis"] != "unknown"
        if trials and not comparable:
            notes.append("No pooled winner: incompatible or unknown clocks or risk-free bases.")
        if trials and any(c["return_basis"] == "raw" for c in cohorts):
            notes.append("Raw returns use a zero hurdle; cash carry is not evidence of skill.")
        best_trial = max(trials, key=lambda t: t.sharpe) if comparable else None
        if best_trial is not None and len(cohorts[0]["clocks"]) > 1:
            # the clock of the best trial's own bars when a trial was recorded with it
            stamps = best_trial.timestamps
            measured = _bar_clock(stamps) if stamps is not None else None
            clock = measured if measured in cohorts[0]["clocks"] else best_trial.periods_per_year
            notes.append(
                "Trials on comparable bars were recorded with clocks of "
                + " and ".join(map(str, cohorts[0]["clocks"]))
                + " periods a year; they are compared per period, and the best trial is"
                f" annualised with {clock}, the clock of its own bars."
            )
            best_trial = replace(best_trial, periods_per_year=clock)
        best = serial = dispersion = None
        dsr = emax = variance = None
        if best_trial is not None:
            best = best_trial.to_dict()
            serial = serial_correlation(best_trial.statistical_returns)
            serial["deflated_sharpe_iid"] = serial["deflated_sharpe_adjusted"] = None
        if comparable and n >= 2:
            variance = statistics.variance([t.sharpe for t in trials])
            emax = analytics.expected_max_sharpe(n, variance)
        if best_trial is not None and serial is not None and n >= 2:
            dsr, serial["deflated_sharpe_iid"], serial["deflated_sharpe_adjusted"] = _judged_dsr(
                best_trial, n, variance or 0.0, serial["rho"]
            )
            dispersion = _dispersion(trials, best_trial, variance or 0.0, serial["rho"])
        aligned = self._aligned(trials) if comparable else []
        sample = [t.statistical_returns for t in aligned]
        pbo, reason, detail = self._pbo(sample, n, seed)
        track = backtest_length = haircut = None
        if best_trial is not None and serial is not None:
            track, backtest_length, haircut = self._search_adjusted(
                best_trial, n, emax, serial["rho"]
            )
        if include_snooping:
            snooping, snooping_reason = self._snooping(aligned, sample, seed, benchmark)
        else:
            snooping, snooping_reason = None, "not requested"
        if n and not comparable:
            reason = snooping_reason = "incompatible or unknown return conventions"
        if n < 2 or best_trial is None or best_trial.n_obs < MIN_OBS:
            verdict = "insufficient"
            if n < 2:
                notes.append("Fewer than 2 trials: significance cannot be deflated.")
            elif best_trial is not None:
                notes.append(f"The best trial has fewer than {MIN_OBS} observations.")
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
        notes.extend(_search_notes(serial, dispersion, seen_elsewhere, n))
        if pbo is not None and pbo > 0.5:
            notes.append(
                f"PBO {pbo:.2f} > 0.5: the in-sample winner usually ranks below the median out of"
                " sample."
            )
        if pbo is None and reason:
            notes.append(f"PBO unavailable: {reason}.")
        notes.extend(_adjustment_notes(track, backtest_length, haircut, snooping))
        notes.extend(_lockbox_notes(lockbox))
        found = {
            "contaminated": lockbox["contaminated"],
            "touching_lockbox": lockbox["trials_touching_lockbox"],
            "after_open": lockbox["trials_after_open"],
            "lockbox_data_changed": lockbox["data_changed"],
            "lockbox_reused": lockbox["used_in_other_study"],
            "lockbox_incomplete": any(e["status"] != "ok" for e in lockbox["events"]),
            "late_seal": lockbox["sealed_after_trials"],
            "ledger_gap": gap,
            "mixed_clocks_or_bases": len(cohorts) > 1,
            "unsealed": not lockbox["sealed"],
            "unknown_seal_order": lockbox["sealed"] and lockbox["sealed_after_trials"] is None,
            "lockbox_reuse_unknown": lockbox["reuse_unknown"],
            "unstamped": lockbox["trials_without_timestamps"],
            "unknown_basis": any(c["return_basis"] == "unknown" for c in cohorts),
            "incomplete_cohort": len(aligned) < n and comparable,
            "insufficient": verdict == "insufficient",
            "repeated_configs": len({t.config_hash for t in trials}) < n,
            "high_pbo": pbo is not None and pbo > 0.5,
            "pbo_unavailable": pbo is None,
            "low_trial_dispersion": dispersion is not None and dispersion["low"],
            "seen_in_other_study": seen_elsewhere["n_trials"],
        }
        blockers = [code for code in BLOCKING_REASONS if found[code]]
        limits = [code for code in LIMITING_REASONS if found[code]]
        return StudyReport(
            name=self.name,
            hypothesis=hypothesis,
            n_trials=n,
            eligibility="blocked"
            if blockers
            else "limited"
            if limits
            else "eligible_within_record",
            eligibility_reasons=tuple(blockers + limits),
            cohorts=cohorts,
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
            serial_correlation=serial,
            trial_dispersion=dispersion,
            seen_elsewhere=seen_elsewhere,
        )

    def _seen_elsewhere(self, conn: Any) -> dict[str, Any]:
        """Trials recorded earlier in another study with the same config hash and timestamp grid
        on the same data: equal data fingerprints, or identical returns that are not constant.
        A sweep cell on another symbol shares config and dates but not returns; a cell that
        never trades has the same zero returns on any data and is evidence of nothing."""
        found = conn.execute(
            "SELECT t.seq AS seq, o.study AS other, t.returns AS returns,"
            " COALESCE(o.data_fingerprint = t.data_fingerprint, 0) AS same_print"
            " FROM study_trials t JOIN study_trials o"
            " ON o.config_hash = t.config_hash AND o.grid = t.grid AND o.study <> t.study"
            " AND o.created_at < t.created_at"
            " AND (o.data_fingerprint = t.data_fingerprint OR o.returns = t.returns)"
            " WHERE t.study = ?",
            (self.name,),
        ).fetchall()
        flat: dict[int, bool] = {}
        rows = []
        for row in found:
            if not row["same_print"]:
                if row["seq"] not in flat:
                    values = _unpack(row["returns"], "d")
                    flat[row["seq"]] = analytics.sharpe_ratio(values, 1) is None
                if flat[row["seq"]]:
                    continue
            rows.append(row)
        studies = {
            name: conn.execute(
                "SELECT COUNT(*) FROM study_trials WHERE study = ?", (name,)
            ).fetchone()[0]
            for name in sorted({r["other"] for r in rows})
        }
        return {"n_trials": len({r["seq"] for r in rows}), "studies": studies}

    @staticmethod
    def _search_adjusted(
        best: Trial, n_trials: int, emax: float | None, rho: float = 0.0
    ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        """MinTRL, MinBTL and haircut Sharpe of the best trial for a search of ``n_trials``.

        A nonzero ``rho`` (see :func:`serial_correlation`) lengthens the minimum track record.
        """
        ppy = best.periods_per_year
        track = {
            "n_obs": best.n_obs,
            "min_trl_obs": analytics.min_track_record_length(
                best.sharpe, 0.0, best.skew, best.kurtosis, SIGNIFICANCE, rho=rho
            ),
            "min_trl_obs_deflated": None
            if emax is None
            else analytics.min_track_record_length(
                best.sharpe, emax, best.skew, best.kurtosis, SIGNIFICANCE, rho=rho
            ),
            "confidence": SIGNIFICANCE,
            "rho": rho,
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
    def _snooping(
        aligned: Sequence[Trial],
        sample: list[Sequence[float]],
        seed: int,
        benchmark: Mapping[int, float] | Sequence[float] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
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
        base = None if benchmark is None else _benchmark_series(benchmark, aligned[0])
        result = snooping_tests(
            sample if base is None else [t.returns for t in aligned],
            base,
            n_boot=_SNOOP_BOOT,
            seed=seed,
            size=1.0 - SIGNIFICANCE,
        )
        detail = result.to_dict()
        detail["best_trial_seq"] = aligned[result.best_index].seq
        detail["n_aligned_trials"] = len(aligned)
        detail["benchmark"] = "zero" if base is None else "series"
        return detail, None

    @staticmethod
    def _pbo(
        sample: list[Sequence[float]], n: int, seed: int
    ) -> tuple[float | None, str | None, dict[str, Any] | None]:
        if not n:
            return None, "no trials", None
        if len(sample) < 2:
            return None, "fewer than 2 trials share a timestamp grid (or length)", None
        length = len(sample[0])
        splits = min(_MAX_SPLITS, (length // _MIN_BLOCK) // 2 * 2)
        if splits < 4:
            return None, f"{length} aligned observations are too few for CSCV (need 20)", None
        result = cscv(
            sample,
            n_splits=splits,
            max_combinations=_PBO_COMBINATIONS,
            seed=seed,
        )
        detail = {
            "n_aligned_trials": len(sample),
            "n_excluded_trials": n - len(sample),
            "n_obs": length,
            "n_splits": result.n_splits,
            "n_combinations": result.n_combinations,
            "n_combinations_total": math.comb(result.n_splits, result.n_splits // 2),
            "pbo_se": result.pbo_se,
            "prob_oos_loss": result.degradation["prob_oos_loss"],
            "degradation": result.degradation,
        }
        return result.pbo, None, detail


# ---------------------------------------------------------------------- internals


def _cohorts(trials: Sequence[Trial]) -> list[dict[str, Any]]:
    """Groups of comparable trials.  Never pool different hurdles or rate strips.

    Trials with a zero hurdle compare by their per-period returns, so the clock a caller
    annualised them with does not split them.  Stamped ones, taken in order of their average
    bar gap (first to last stamp over the returns), join the first group whose smallest gap is
    more than ``1 / _COHORT_GAP_RATIO`` of theirs and that holds a trial with their stored clock
    or their bar spacing (:func:`_spacing`).  The average counts the gaps a trial skips, so a
    series stamped only on its trade days or missing a few bars stays with its daily
    neighbours (a factor of about 2); the clock or spacing keeps daily bars apart from two bars
    a day and hourly from half-hourly ones, and weekly bars differ from daily ones by 5.  An
    unstamped zero-hurdle trial joins the first such group holding a trial with its stored
    clock.  Other trials, and those with a nonzero hurdle (which depends on the clock), group
    by stored ``periods_per_year`` and hurdle.

    ``spacing`` describes a stamped group's bars (:func:`_spacing` of its first trial),
    ``clocks`` lists the stored clocks of a group and ``periods_per_year`` is the clock of the
    spacing of its longest stamped trial when a trial was recorded with it, else the most
    common one (the smallest on a tie).
    """

    def gap(stamps: Sequence[int]) -> float:
        return (stamps[-1] - stamps[0]) / (len(stamps) - 1)

    def zero_hurdle(trial: Trial) -> bool:
        return not isinstance(trial.risk_free, tuple) and trial.risk_free == 0.0

    stamped = sorted(
        (gap(t.timestamps), i, t.timestamps)
        for i, t in enumerate(trials)
        if t.timestamps is not None and zero_hurdle(t)
    )
    keys: dict[int, tuple[object, ...]] = {}
    clusters: list[tuple[float, set[int], set[str]]] = []  # smallest gap, clocks, spacings
    for average, i, stamps in stamped:
        ppy, spacing = trials[i].periods_per_year, _spacing(stamps)
        k = next(
            (
                k
                for k, (smallest, cl, sp) in enumerate(clusters)
                if average < _COHORT_GAP_RATIO * smallest and (ppy in cl or spacing in sp)
            ),
            None,
        )
        if k is None:
            k = len(clusters)
            clusters.append((average, set(), set()))
        clusters[k][1].add(ppy)
        clusters[k][2].add(spacing)
        keys[i] = ("gap", k)
    for i, trial in enumerate(trials):
        if i in keys:
            continue
        joined = None
        if trial.timestamps is None and zero_hurdle(trial):
            ppy = trial.periods_per_year
            joined = next((k for k, (_, cl, _) in enumerate(clusters) if ppy in cl), None)
        keys[i] = (
            ("gap", joined)
            if joined is not None
            else ("clock", trial.periods_per_year, trial.risk_free)
        )
    groups: dict[tuple[object, ...], dict[str, Any]] = {}
    for i, trial in enumerate(trials):
        rate, stamps = trial.risk_free, trial.timestamps
        key = keys[i]
        if key not in groups:
            groups[key] = {
                "spacing": None,
                "periods_per_year": trial.periods_per_year,
                "clocks": {},
                "return_basis": trial.return_basis,
                "risk_free": rate if not isinstance(rate, tuple) else None,
                "series_sha256": hashlib.sha256(_pack(rate, "d")).hexdigest()
                if isinstance(rate, tuple)
                else None,
                "n_trials": 0,
                "_stamps": None,
            }
        group = groups[key]
        group["n_trials"] += 1
        clocks = group["clocks"]
        clocks[trial.periods_per_year] = clocks.get(trial.periods_per_year, 0) + 1
        if key[0] == "gap" and stamps is not None:
            if group["spacing"] is None:
                group["spacing"] = _spacing(stamps)
            if group["_stamps"] is None or len(stamps) > len(group["_stamps"]):
                group["_stamps"] = stamps
    out = []
    for group in groups.values():
        clocks, stamps = group.pop("clocks"), group.pop("_stamps")
        measured = _bar_clock(stamps) if stamps else None
        group["clocks"] = sorted(clocks)
        group["periods_per_year"] = (
            measured if measured in clocks else min(clocks, key=lambda c: (-clocks[c], c))
        )
        out.append(group)
    return out


def serial_correlation(values: Sequence[float]) -> dict[str, Any]:
    """Lag-1 autocorrelation of ``values`` and the ``rho`` the Sharpe tests use for them.

    ``rho`` is the autocorrelation when it exceeds ``2 / sqrt(T)`` (about two standard errors
    under independence) and ``0.0`` otherwise.  A positive ``rho`` widens the variance of the
    Sharpe estimate (:func:`vietquant.analytics.probabilistic_sharpe_ratio`); a negative one
    would narrow it, so it is never used.  ``lag1`` is ``None`` for a flat or 2-value series.
    """
    n = len(values)
    threshold = 2.0 / math.sqrt(n)
    mean = math.fsum(values) / n
    dev = [v - mean for v in values]
    c0 = math.fsum(d * d for d in dev)
    lag1 = (
        math.fsum(a * b for a, b in zip(dev, dev[1:], strict=False)) / c0
        if c0 > 0.0 and n > 2
        else None
    )
    rho = lag1 if lag1 is not None and lag1 > threshold else 0.0
    return {"lag1": lag1, "threshold": threshold, "rho": rho}


def _judged_dsr(
    best: Trial, n_trials: int, variance: float, rho: float
) -> tuple[float | None, float | None, float | None]:
    """``(judged, independent, autocorrelated)`` deflated Sharpe probabilities of ``best``.

    With ``rho`` the lower of the two is judged; without it only the independent one exists.
    """
    args = (best.sharpe, best.n_obs, best.skew, best.kurtosis, n_trials, variance)
    iid = analytics.deflated_sharpe_ratio(*args)
    if rho == 0.0:
        return iid, iid, None
    adjusted = analytics.deflated_sharpe_ratio(*args, rho=rho)
    return (None if iid is None or adjusted is None else min(iid, adjusted)), iid, adjusted


def _dispersion(
    trials: Sequence[Trial], best: Trial, variance: float, rho: float
) -> dict[str, Any] | None:
    """Is the spread of the trials' Sharpe ratios below what unskilled trials would give?

    Unskilled trials of ``T`` observations whose returns correlate as ``R`` have per-period
    Sharpe estimates with covariance ``S = R / (T - 1)``.  With ``A = (I - 11'/n) S``, the
    sample variance ``V`` of ``n`` of them has ``E[(n - 1) V] = tr(A)`` and
    ``Var[(n - 1) V] = 2 tr(A^2)``, so ``(n - 1) V tr(A) / tr(A^2)`` is close to chi-square
    with ``tr(A)^2 / tr(A^2)`` degrees of freedom (Satterthwaite); ``p_value`` is its lower
    tail.  ``R`` is measured on the trials: trials on one timestamp grid (or of one length
    without timestamps) correlate as their returns do, trials on different grids count as
    independent.  The cells of a complete sweep are correlated, so their small spread is
    expected; a spread below even that comes from recording a selected subset.

    Trials whose returns are constant have no sampling noise and are left out; ``None`` when
    fewer than two remain or the correlations leave no spread to expect (identical trials, whose
    expected spread is under ``1e-9`` of ``tr(S)``).  Above
    ``_DISPERSION_WORK`` multiply-adds for the correlations the check uses every k-th trial in
    recording order (``n_trials_tested``).  ``deflated_sharpe_at_floor`` is the deflated
    probability of the best trial over all trials with the expected spread when the observed
    one is smaller.
    """
    tested = [t for t in trials if analytics.sharpe_ratio(t.statistical_returns, 1) is not None]

    def work(subset: Sequence[Trial]) -> int:
        sizes: dict[str, list[int]] = {}
        for t in subset:
            sizes.setdefault(_grid_key(t.timestamps, t.n_obs), []).append(t.n_obs)
        return sum(len(group) ** 2 * group[0] // 2 for group in sizes.values())

    step = 1
    while work(tested[::step]) > _DISPERSION_WORK:
        step += 1
    tested = tested[::step]
    n = len(tested)
    if n < 2:
        return None
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(tested):
        groups.setdefault(_grid_key(t.timestamps, t.n_obs), []).append(i)
    rows = [0.0] * n  # row sums of S
    trace = squares = 0.0  # tr(S) and the sum of the squared entries of S
    for members in groups.values():
        size = tested[members[0]].n_obs
        scale = 1.0 / (size - 1)
        unit = []
        for i in members:
            values = tested[i].statistical_returns
            mean = math.fsum(values) / size
            sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / size)
            unit.append([(v - mean) / sd for v in values])
        for a, i in enumerate(members):
            rows[i] += scale
            trace += scale
            squares += scale * scale
            for b in range(a + 1, len(members)):
                cov = sum(map(operator.mul, unit[a], unit[b])) / size * scale
                rows[i] += cov
                rows[members[b]] += cov
                squares += 2.0 * cov * cov
    total = math.fsum(rows)
    t1 = trace - total / n
    t2 = squares - 2.0 * math.fsum(r * r for r in rows) / n + total * total / (n * n)
    if t1 <= 1e-9 * trace or t2 <= 0.0:
        return None  # identical trials: the expected spread is rounding noise
    spread = statistics.variance([t.sharpe for t in tested])
    df = t1 * t1 / t2
    p = 1.0 - chi2_sf((n - 1) * spread * t1 / t2, df)
    expected = t1 / (n - 1)
    floor, _, _ = _judged_dsr(best, len(trials), max(variance, expected), rho)
    return {
        "sr_variance": spread,
        "noise_variance": expected,
        "degrees_of_freedom": df,
        "n_trials_tested": n,
        "p_value": p,
        "low": p < 1.0 - SIGNIFICANCE,
        "deflated_sharpe_at_floor": floor,
    }


def _search_notes(
    serial: Mapping[str, Any] | None,
    dispersion: Mapping[str, Any] | None,
    seen: Mapping[str, Any],
    n_trials: int,
) -> list[str]:
    notes: list[str] = []
    if serial is not None and serial["rho"] and serial["deflated_sharpe_iid"] is not None:
        notes.append(
            f"The best trial's lag-1 autocorrelation {serial['lag1']:.3f} exceeds 2/sqrt(T) ="
            f" {serial['threshold']:.3f}: its returns hold fewer independent observations than"
            f" periods. The lower deflated probability is judged:"
            f" {_prob(serial['deflated_sharpe_adjusted'])} with it,"
            f" {_prob(serial['deflated_sharpe_iid'])} for independent returns."
        )
    if dispersion is not None and dispersion["low"]:
        notes.append(
            "The trials' Sharpe ratios vary less than unskilled trials with the same return"
            f" correlations would (variance {dispersion['sr_variance']:.3g} against"
            f" {dispersion['noise_variance']:.3g} expected, p = {dispersion['p_value']:.3f}):"
            " they look like a selected subset of a larger search. With the expected spread the"
            f" deflated probability is {_prob(dispersion['deflated_sharpe_at_floor'])}."
        )
    if seen["n_trials"]:
        where = ", ".join(f"{name} ({count} trials)" for name, count in seen["studies"].items())
        notes.append(
            f"{seen['n_trials']} of {n_trials} trials were recorded earlier with the same config,"
            f" timestamps and data in other studies: {where}. That search is not counted here."
        )
    return notes


def _prob(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"


def _pbo_line(pbo: float | None, reason: str | None, detail: Mapping[str, Any] | None) -> str:
    """``PBO`` with its Monte Carlo error (2 standard errors) and the out-of-sample loss rate."""
    if pbo is None or detail is None:
        return f"  PBO: unavailable ({reason})"
    used, total, se = detail["n_combinations"], detail["n_combinations_total"], detail["pbo_se"]
    if se == 0.0:
        spread = f" (all {used} combinations)"
    elif se is None:
        spread = f" ({used} of {total} combinations)"
    else:
        spread = f" ± {2.0 * se:.3f} (2 s.e., {used} of {total} combinations)"
    return f"  PBO: {pbo:.3f}{spread}; P(out-of-sample loss) {detail['prob_oos_loss']:.3f}"


def _benchmark_series(
    benchmark: Mapping[int, float] | Sequence[float], trial: Trial
) -> list[float]:
    """The benchmark return of every observation of ``trial`` (an aligned trial)."""
    if isinstance(benchmark, Mapping):
        if trial.timestamps is None:
            raise StudyError("a benchmark mapping needs trials recorded with timestamps")
        missing = [ts for ts in trial.timestamps if ts not in benchmark]
        if missing:
            raise StudyError(
                f"the benchmark has no return at {len(missing)} trial timestamp(s), first"
                f" {_iso(missing[0])}"
            )
        values = [float(benchmark[ts]) for ts in trial.timestamps]
    else:
        if trial.timestamps is not None:
            raise StudyError("the trials have timestamps: pass the benchmark as ts_ns -> return")
        values = [float(v) for v in benchmark]
        if len(values) != trial.n_obs:
            raise StudyError(
                f"the benchmark has {len(values)} returns for {trial.n_obs} trial ones"
            )
    if any(not math.isfinite(v) for v in values):
        raise StudyError("benchmark returns must be finite")
    return values


def _fingerprint_v0_4(data: MarketData) -> str:
    """The data fingerprint VietQuant 0.4.0 and earlier stored for a lockbox: SHA-256 over
    ``marketdata``, then per symbol ``|symbol|bar count``, its timestamps and its open, high,
    low, close and volume series as comma-joined text, then a zero byte.  Used only to recognise
    lockbox hashes written by those versions."""
    digest = hashlib.sha256(b"marketdata")
    for symbol in data.symbols:
        stamps, _ = data.series(symbol, "close")
        digest.update(f"|{symbol}|{len(stamps)}".encode())
        digest.update(",".join(map(str, stamps)).encode())
        for name in ("open", "high", "low", "close", "volume"):
            digest.update(",".join(map(str, data.series(symbol, name)[1])).encode())
    digest.update(b"\x00")
    return digest.hexdigest()


def _lockbox_span(data: MarketData, start: int) -> tuple[str, int, int]:
    """Symbols (JSON list) and first and last timestamp of the bars at or after ``start``."""
    timeline = data.timeline
    return (
        json.dumps(sorted(data.symbols)),
        timeline[bisect_left(timeline, start)],
        timeline[-1],
    )


@dataclass(frozen=True, slots=True)
class _SymbolSample:
    """Sampled lockbox returns of one symbol.

    ``step`` is the median gap between its bars (ns, ``0`` with fewer than two bars), ``first``
    and ``last`` its first and last lockbox bar; for each sampled bar ``stamps`` holds the
    timestamp and ``before``, ``own`` and ``after`` the returns of the bar before it, of the bar
    itself and of the bar after it.
    """

    step: int
    first: int
    last: int
    stamps: tuple[int, ...]
    before: tuple[float, ...]
    own: tuple[float, ...]
    after: tuple[float, ...]


# Lockbox symbols (None when not recorded), first and last bar, and per-symbol samples.
_Span = tuple[frozenset[str] | None, int, int, "dict[str, _SymbolSample] | None"]


def _lockbox_sample(data: MarketData, start: int) -> str:
    """JSON sample of the returns of ``data`` at or after ``start``, per symbol.

    For every symbol with a lockbox bar: its bar spacing, first and last lockbox bar, and the
    close-to-close returns around half of its lockbox bars (at most 256).  A bar is sampled
    when a hash of its timestamp falls below that share, so two lockboxes over overlapping dates
    sample the same bars there, whatever their length.  Returns do not change when a whole
    series is rescaled (a split re-adjustment).
    """
    ranks: dict[int, float] = {}

    def rank(ts: int) -> float:
        if ts not in ranks:
            digest = hashlib.blake2b(str(ts).encode(), digest_size=8).digest()
            ranks[ts] = int.from_bytes(digest, "big") / 2.0**64
        return ranks[ts]

    def ret(closes: Sequence[Any], i: int) -> float:
        return float(closes[i] / closes[i - 1] - 1)

    out: dict[str, list[Any]] = {}
    for symbol in data.symbols:
        stamps, closes = data.series(symbol, "close")
        lo = bisect_left(stamps, start)
        if lo == len(stamps):
            continue
        gaps = sorted(b - a for a, b in zip(stamps, stamps[1:], strict=False))
        share = min(_SAMPLE_SHARE, _SAMPLE_BARS / (len(stamps) - lo))
        picked = [
            i
            for i in range(max(lo, 2), len(stamps) - 1)
            if rank(stamps[i]) < share and all(closes[k] != 0 for k in (i - 2, i - 1, i))
        ]
        returns = [
            v for i in picked for v in (ret(closes, i - 1), ret(closes, i), ret(closes, i + 1))
        ]
        out[symbol] = [
            gaps[len(gaps) // 2] if gaps else 0,
            stamps[lo],
            stamps[-1],
            base64.b64encode(_pack([stamps[i] for i in picked], "q")).decode("ascii"),
            base64.b64encode(_pack(returns, "f")).decode("ascii"),
        ]
    return json.dumps({"v": 2, "symbols": out}, sort_keys=True)


def _read_sample(text: str | None) -> dict[str, _SymbolSample] | None:
    """The per-symbol samples of a stored lockbox sample; ``None`` for none or an older form."""
    if text is None:
        return None
    raw = json.loads(text)
    if not isinstance(raw, dict) or raw.get("v") != 2:
        return None
    samples = {}
    for symbol, (step, first, last, stamps, returns) in raw["symbols"].items():
        values = _unpack(base64.b64decode(returns), "f")
        samples[symbol] = _SymbolSample(
            step,
            first,
            last,
            tuple(_unpack(base64.b64decode(stamps), "q")),
            tuple(values[0::3]),
            tuple(values[1::3]),
            tuple(values[2::3]),
        )
    return samples


def _correlation(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    mx, my = math.fsum(x) / n, math.fsum(y) / n
    sxx = math.fsum((a - mx) ** 2 for a in x)
    syy = math.fsum((b - my) ** 2 for b in y)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    return math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / math.sqrt(sxx * syy)


def _matching(a: _SymbolSample, b: _SymbolSample) -> tuple[int, float | None]:
    """Sampled bars ``a`` and ``b`` share and, over those, the best correlation of ``a``'s
    returns with ``b``'s at lag -1, 0 or +1 (a bar stamped at its open in one and at its close
    in the other is one bar apart); ``None`` when the returns do not vary."""
    where = {ts: k for k, ts in enumerate(b.stamps)}
    shared = [(i, where[ts]) for i, ts in enumerate(a.stamps) if ts in where]
    if len(shared) < _SAMPLE_MIN_SHARED:
        return len(shared), None
    mine = [a.own[i] for i, _ in shared]
    found = [
        _correlation(mine, [column[k] for _, k in shared]) for column in (b.before, b.own, b.after)
    ]
    values = [c for c in found if c is not None]
    return len(shared), (max(values) if values else None)


def _same_spacing(a: _SymbolSample, b: _SymbolSample) -> bool:
    return a.step > 0 and b.step > 0 and abs(a.step - b.step) <= 0.1 * max(a.step, b.step)


def _offset_matches(a: _SymbolSample, b: _SymbolSample) -> tuple[int, int]:
    """The most nonzero sampled returns of ``a`` equal to ones of ``b`` at one constant time
    offset, and that offset (ns, ``b`` minus ``a``): the same bars stamped in another time zone
    or some bars later.  Returns are stored as float32, so a copy of the same prices matches
    exactly while other data rarely matches at one offset.  Only values that occur once in
    each sample count: prices a few ticks apart repeat the same returns on any data."""
    count_a, count_b = Counter(a.own), Counter(b.own)
    where = {
        r: ts
        for ts, r in zip(b.stamps, b.own, strict=True)
        if r and count_b[r] == 1 and count_a[r] == 1
    }
    offsets = Counter(where[r] - ts for ts, r in zip(a.stamps, a.own, strict=True) if r in where)
    if not offsets:
        return 0, 0
    offset, count = min(offsets.items(), key=lambda item: (-item[1], abs(item[0])))
    return count, offset


def _duration(ns: int) -> str:
    for unit, size in (("day", 86_400), ("hour", 3_600), ("minute", 60), ("second", 1)):
        if ns % (size * 10**9) == 0:
            count = ns // (size * 10**9)
            return f"{count} {unit}{'' if count == 1 else 's'}"
    return f"{ns} ns"


def _symbol_reuse(a: _SymbolSample, b: _SymbolSample) -> str | None:
    """Why one symbol in two lockboxes counts as the same data, or ``None`` when its lockbox
    dates do not overlap or its sampled returns show other data.  A comparison that cannot
    decide counts as the same data."""
    if not (a.first <= b.last and b.first <= a.last):
        return None
    if not _same_spacing(a, b):
        return "the bar spacing differs, so the samples cannot be compared"
    shared, best = _matching(a, b)
    if shared < _SAMPLE_MIN_SHARED:
        return (
            f"only {shared} sampled bars are shared (need {_SAMPLE_MIN_SHARED}), so the samples"
            " cannot be compared"
        )
    if best is None:
        return "its sampled returns do not vary, so they cannot be compared"
    if best >= _SAMPLE_OTHER:
        return f"the sampled returns match (correlation {best:.2f})"
    count, offset = _offset_matches(a, b)
    if count >= _SAMPLE_OFFSET:
        return f"{count} sampled returns are equal with stamps {_duration(abs(offset))} apart"
    return None


def _renamed(mine: Mapping[str, _SymbolSample], theirs: Mapping[str, _SymbolSample]) -> list[str]:
    """Symbols of ``mine`` whose sampled returns are those of a symbol of ``theirs`` under
    another name (a renamed ticker): equal spacing, overlapping dates and a best lag
    correlation of at least 0.95.  Up to ``_RENAME_PAIRS`` pairs of unshared symbols every
    pair is compared, so a copy with small price differences is found; beyond that the
    candidates share at least 3 sampled returns exactly."""
    own_only = [name for name in mine if name not in theirs]
    their_only = [name for name in theirs if name not in mine]
    every_pair = len(own_only) * len(their_only) <= _RENAME_PAIRS
    index: dict[tuple[int, float], list[str]] = {}
    if not every_pair:
        for name in their_only:
            s = theirs[name]
            for ts, r in zip(s.stamps, s.own, strict=True):
                if r:
                    index.setdefault((ts, r), []).append(name)
    found = []
    for name in own_only:
        s = mine[name]
        if every_pair:
            candidates = their_only
        else:
            hits = Counter(
                other
                for ts, r in zip(s.stamps, s.own, strict=True)
                for other in index.get((ts, r), ())
            )
            candidates = [o for o, k in hits.items() if k >= 3]
        for other in sorted(candidates):
            t = theirs[other]
            if not _same_spacing(s, t) or not (s.first <= t.last and t.first <= s.last):
                continue
            _, best = _matching(s, t)
            if best is not None and best >= _SAMPLE_RENAMED:
                found.append(f"{name} has returns almost equal to {other} (correlation {best:.2f})")
    return found


def _reuse_reasons(mine: Sequence[_Span], theirs: _Span, same_hash: bool) -> list[str]:
    """Why another study's lockbox opening counts as a look at this study's lockbox.

    Equal digests, or any symbol of an overlapping lockbox that holds the same data or cannot
    be told apart, or a symbol renamed between the two.  One such symbol is enough; a symbol
    whose returns differ never outweighs it.  Spans without a sample count on shared symbols;
    spans without symbols say nothing here (see :func:`_reuse_unknown`)."""
    if same_hash:
        return ["the same lockbox data"]
    symbols, first, last, sample = theirs
    reasons: list[str] = []
    for own_symbols, own_first, own_last, own_sample in mine:
        if not (first <= own_last and own_first <= last):
            continue
        if symbols is None or own_symbols is None:
            continue
        shared = sorted(symbols & own_symbols)
        if own_sample is None or sample is None:
            if shared:
                reasons.append(
                    f"{', '.join(shared[:3])}{' and others' if len(shared) > 3 else ''}:"
                    " recorded without a return sample, so the data cannot be compared"
                )
            continue
        for symbol in shared:
            if symbol in own_sample and symbol in sample:
                why = _symbol_reuse(own_sample[symbol], sample[symbol])
                if why is not None:
                    reasons.append(f"{symbol}: {why}")
        reasons.extend(_renamed(own_sample, sample))
    return list(dict.fromkeys(reasons))


def _reuse_unknown(mine: Sequence[_Span], theirs: _Span) -> bool:
    """Whether two lockboxes overlap in time and one was opened before symbols were recorded,
    so nothing says whether they hold the same data."""
    symbols, first, last, _ = theirs
    return any(
        (symbols is None or own_symbols is None) and first <= own_last and own_first <= last
        for own_symbols, own_first, own_last, _ in mine
    )


def _event_span(event: Any) -> _Span:
    """The span of a lockbox event row.  An event recorded before symbols and dates were stored
    runs from its start to the time it was opened (real bars cannot be later), symbols unknown.
    """
    if event["symbols"] is None:
        opened = _ns(datetime.fromisoformat(event["opened_at"]), "opened_at")
        return None, event["start_ns"], opened, None
    symbols = frozenset(json.loads(event["symbols"]))
    return symbols, event["first_ns"], event["last_ns"], _read_sample(event["sample"])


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
        against = "the benchmark" if snooping["benchmark"] == "series" else "zero"
        if p >= 1.0 - SIGNIFICANCE:
            notes.append(
                f"SPA (Hansen) p = {p:.3f}: the best of {k} aligned trials is not significantly"
                f" better than {against} after the search"
                f" (Reality Check p = {snooping['rc_pvalue']:.3f})."
            )
        else:
            notes.append(
                f"SPA (Hansen) p = {p:.3f}; Romano-Wolf StepM finds {len(snooping['superior'])} of"
                f" {k} aligned trials superior to {against} at the family-wise level"
                f" {1.0 - SIGNIFICANCE:.2f}."
                + (
                    " Against zero, market exposure alone can pass: a long-only study needs a"
                    " market benchmark (Study.report(benchmark=...)) to test excess return."
                    if against == "zero"
                    else ""
                )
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
    if box["used_in_other_study"]:
        counts = box["reuse_reason_counts"]
        why = "; ".join(
            f"{name}: {', '.join(reasons)}"
            + (f" and {counts[name] - len(reasons)} more" if counts[name] > len(reasons) else "")
            for name, reasons in box["reuse_reasons"].items()
        )
        notes.append(
            "The lockbox period was also opened in another study on overlapping dates, so it is"
            f" not fresh out-of-sample data ({why})."
        )
    if box["reuse_unknown"]:
        notes.append(
            f"A lockbox of {', '.join(box['reuse_unknown'])} may overlap these dates, and one of"
            " the openings was recorded before symbols were stored. If both hold the same data,"
            " this lockbox is not fresh."
        )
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
