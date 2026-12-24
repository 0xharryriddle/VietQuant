"""Validating a regime/indicator *filter* without fooling yourself.

A filter is defined by a **score** series in ``[0, 1]`` (typically a causal rolling percentile
of an indicator, ``None`` during warm-up), a ``sign`` (``+1`` trades when the score is high,
``-1`` when ``1 - score`` is high), a threshold ``q``, hysteresis and a minimum duration.  The
strategy being filtered is represented by its per-bar ``returns``; time out of the market earns
0.  The metric is the annualised Sharpe ratio of those filtered daily returns, computed by
:func:`vietquant.analytics.sharpe_ratio` (sample standard deviation).  A flat filtered series
(for example one that never trades) has no Sharpe: it is ``None`` in every result.  Selection
and the random-timing comparison need an order, so there ``None`` ranks as 0.0.

Causality contract
------------------
* ``score[t]`` must use data up to and including bar ``t`` only; this module cannot check that.
* The exposure mask at ``t`` depends on ``score[:t+1]`` only, and the position held during bar
  ``t`` is the mask at ``t - shift`` (``shift=1``: decide on the close of ``t-1``).
* :func:`walk_forward_filter` selects ``(sign, q)`` on in-sample data only; the OOS segment never
  influences selection, and the optional ``holdout_start`` tail is never touched.
* :class:`Holdout` evaluates one frozen filter on the final segment exactly once; give it a
  ``store`` and the single use is remembered across processes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import compress
from pathlib import Path
from typing import Any

from vietquant.analytics import resolve_periods_per_year, sharpe_ratio, warn_annualization
from vietquant.core.domain import to_ns
from vietquant.tables import Table

__all__ = [
    "FilterFamily",
    "Holdout",
    "HoldoutUsedError",
    "WalkForwardResult",
    "evaluate_filter",
    "filter_mask",
    "random_filter_benchmark",
    "random_masks",
    "select_threshold",
    "walk_forward_filter",
]

DEFAULT_QS = tuple(round(0.1 + 0.05 * k, 2) for k in range(17))  # 0.10 .. 0.90


# --------------------------------------------------------------------------- core


def _returns(values: Sequence[float | None]) -> list[float]:
    out = []
    for v in values:
        if v is None:
            out.append(0.0)
        elif isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise ValueError("returns must be finite numbers (None counts as 0)")
        else:
            out.append(float(v))
    return out


def _check_params(
    *, sign: int, q: float, hysteresis: float, min_duration: int, shift: int, ppy: int
) -> None:
    if sign not in (1, -1) or isinstance(sign, bool):
        raise ValueError("sign must be +1 or -1")
    if isinstance(q, bool) or not isinstance(q, int | float) or not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if isinstance(hysteresis, bool) or not isinstance(hysteresis, int | float) or hysteresis < 0:
        raise ValueError("hysteresis must be >= 0")
    if isinstance(min_duration, bool) or not isinstance(min_duration, int) or min_duration < 1:
        raise ValueError("min_duration must be an integer >= 1")
    if isinstance(shift, bool) or not isinstance(shift, int) or shift < 0:
        raise ValueError("shift must be an integer >= 0")
    if isinstance(ppy, bool) or not isinstance(ppy, int) or ppy < 1:
        raise ValueError("periods_per_year must be a positive integer")


def filter_mask(
    score: Sequence[float | None],
    *,
    sign: int = 1,
    q: float,
    hysteresis: float = 0.0,
    min_duration: int = 1,
) -> list[bool]:
    """Causal on/off state per bar from a score in ``[0, 1]``.

    With ``s = score`` (``sign=+1``) or ``1 - score`` (``sign=-1``) the filter turns on when
    ``s > q + hysteresis`` and off when ``s < q - hysteresis`` (with ``hysteresis=0``: on iff
    ``s > q``).  A state, once entered, lasts at least ``min_duration`` bars; a ``None`` score
    (warm-up) keeps the current state (initially off).  ``mask[t]`` uses ``score[:t+1]`` only.
    """
    _check_params(sign=sign, q=q, hysteresis=hysteresis, min_duration=min_duration, shift=0, ppy=1)
    hi, lo = q + hysteresis, q - hysteresis
    state = False
    age = min_duration  # the initial state may be left immediately
    out: list[bool] = []
    for raw in score:
        if raw is not None:
            if not math.isfinite(raw) or not 0.0 <= raw <= 1.0:
                raise ValueError("score values must be None or in [0, 1]")
            s = raw if sign > 0 else 1.0 - raw
            if age >= min_duration:
                if not state and s > hi:
                    state, age = True, 0
                elif state and s < lo:
                    state, age = False, 0
        age += 1
        out.append(state)
    return out


def _positions(mask: Sequence[bool], shift: int) -> list[bool]:
    if shift == 0:
        return list(mask)
    return [False] * min(shift, len(mask)) + list(mask[: max(0, len(mask) - shift)])


def _mask_sharpe(r: Sequence[float], pos: Sequence[bool], ppy: int) -> float | None:
    """Sharpe of ``r`` where out-of-position bars earn 0 (``None`` if the series is flat)."""
    return sharpe_ratio([v if p else 0.0 for v, p in zip(r, pos, strict=True)], ppy)


def _rank(sharpe: float | None) -> float:
    """Order key of a Sharpe: an undefined (flat) one ranks as 0.0."""
    return 0.0 if sharpe is None else sharpe


def _switches(pos: Sequence[bool]) -> int:
    return sum(a != b for a, b in zip(pos, pos[1:], strict=False))


def evaluate_filter(
    returns: Sequence[float | None],
    score: Sequence[float | None],
    *,
    sign: int = 1,
    q: float,
    hysteresis: float = 0.0,
    min_duration: int = 1,
    shift: int = 1,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Performance of ``returns`` gated by the filter: ``sharpe, ann_return, exposure, n_switches``.

    Position during bar ``t`` is ``mask[t - shift]``; out-of-market bars count as 0 return, so
    the Sharpe is that of the whole filtered daily series (not just in-market days); ``None``
    when that series is flat.
    """
    r = _returns(returns)
    if len(score) != len(r):
        raise ValueError("returns and score must have equal length")
    if not r:
        raise ValueError("returns must not be empty")
    _check_params(
        sign=sign, q=q, hysteresis=hysteresis, min_duration=min_duration, shift=shift,
        ppy=periods_per_year,
    )  # fmt: skip
    pos = _positions(
        filter_mask(score, sign=sign, q=q, hysteresis=hysteresis, min_duration=min_duration),
        shift,
    )
    kept = list(compress(r, pos))
    n = len(r)
    return {
        "sharpe": _mask_sharpe(r, pos, periods_per_year),
        "ann_return": math.fsum(kept) / n * periods_per_year,
        "exposure": len(kept) / n,
        "n_switches": _switches(pos),
        "n_bars": n,
    }


@dataclass(frozen=True, slots=True)
class FilterFamily:
    """Fixed score series plus the knobs that are *not* tuned (hysteresis, duration, shift)."""

    score: tuple[float | None, ...]
    hysteresis: float = 0.0
    min_duration: int = 1
    shift: int = 1
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", tuple(self.score))
        _check_params(
            sign=1, q=0.5, hysteresis=self.hysteresis, min_duration=self.min_duration,
            shift=self.shift, ppy=self.periods_per_year,
        )  # fmt: skip

    def mask(self, *, sign: int, q: float) -> list[bool]:
        return filter_mask(
            self.score, sign=sign, q=q, hysteresis=self.hysteresis, min_duration=self.min_duration
        )

    def evaluate(self, returns: Sequence[float | None], *, sign: int, q: float) -> dict[str, Any]:
        return evaluate_filter(
            returns, self.score, sign=sign, q=q, hysteresis=self.hysteresis,
            min_duration=self.min_duration, shift=self.shift,
            periods_per_year=self.periods_per_year,
        )  # fmt: skip

    def select(self, returns: Sequence[float | None], **kwargs: Any) -> dict[str, Any]:
        return select_threshold(
            returns, self.score, hysteresis=self.hysteresis, min_duration=self.min_duration,
            shift=self.shift, periods_per_year=self.periods_per_year, **kwargs,
        )  # fmt: skip


# --------------------------------------------------------------------------- selection


def select_threshold(
    returns: Sequence[float | None],
    score: Sequence[float | None],
    *,
    qs: Sequence[float] = DEFAULT_QS,
    signs: Sequence[int] = (1, -1),
    plateau: int = 1,
    hysteresis: float = 0.0,
    min_duration: int = 1,
    shift: int = 1,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Pick ``(sign, q)`` by plateau, not by the single best Sharpe.

    For every sign the Sharpe curve over ``qs`` is smoothed by the mean over the ``+-plateau``
    neighbouring thresholds (fewer at the edges); the winner has the highest *smoothed* value,
    so a broad plateau beats an isolated spike (a flat filter's undefined Sharpe counts as 0.0
    in the smoothing and stays ``None`` in ``sharpe``).  Returns ``sign, q, sharpe, smoothed``
    of the winner and ``curve``: ``Table(sign, q, sharpe, smoothed)``.
    """
    grid = sorted({float(q) for q in qs})
    if not grid:
        raise ValueError("qs must not be empty")
    if not signs or any(s not in (1, -1) for s in signs):
        raise ValueError("signs must be a non-empty subset of (+1, -1)")
    if isinstance(plateau, bool) or not isinstance(plateau, int) or plateau < 0:
        raise ValueError("plateau must be an integer >= 0")
    r = _returns(returns)
    if len(score) != len(r) or not r:
        raise ValueError("returns and score must be non-empty and of equal length")
    rows: list[dict[str, object]] = []
    best: tuple[float, dict[str, object]] | None = None
    for sign in dict.fromkeys(signs):
        sharpes: list[float | None] = []
        for q in grid:
            _check_params(
                sign=sign, q=q, hysteresis=hysteresis, min_duration=min_duration, shift=shift,
                ppy=periods_per_year,
            )  # fmt: skip
            pos = _positions(
                filter_mask(
                    score, sign=sign, q=q, hysteresis=hysteresis, min_duration=min_duration
                ),
                shift,
            )
            sharpes.append(_mask_sharpe(r, pos, periods_per_year))
        for k, q in enumerate(grid):
            window = [_rank(v) for v in sharpes[max(0, k - plateau) : k + plateau + 1]]
            row = {
                "sign": sign,
                "q": q,
                "sharpe": sharpes[k],
                "smoothed": math.fsum(window) / len(window),
            }
            rows.append(row)
            if best is None or row["smoothed"] > best[0]:  # type: ignore[operator]
                best = (row["smoothed"], row)  # type: ignore[assignment]
    assert best is not None
    chosen = best[1]
    return {
        "sign": chosen["sign"],
        "q": chosen["q"],
        "sharpe": chosen["sharpe"],
        "smoothed": chosen["smoothed"],
        "curve": Table.from_rows(rows, ["sign", "q", "sharpe", "smoothed"], name="threshold_curve"),
    }


# --------------------------------------------------------------------------- walk-forward


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    """Anchored walk-forward of a filter.

    ``folds``: ``fold, is_start, is_end, oos_start, oos_end, sign, q, is_sharpe, oos_sharpe``;
    ``oos_returns`` / ``oos_ts`` the stitched out-of-sample filtered returns;
    ``stitched_sharpe`` their Sharpe; ``threshold_stability`` a dict with ``q_mean, q_std,
    q_range, sign_agreement`` (share of folds using the most common sign) and ``n_changes``
    (folds whose ``(sign, q)`` differs from the previous fold).
    """

    folds: Table
    oos_returns: list[float]
    oos_ts: list[Any]
    stitched_sharpe: float | None
    threshold_stability: dict[str, float]


def _clock(ts: Sequence[Any], periods_per_year: int | None) -> int:
    """``periods_per_year``, else the periods per year of the bar times ``ts``
    (:func:`vietquant.analytics.resolve_periods_per_year`; a naive datetime is read as UTC),
    whose warning names the caller of the public function.  Bar numbers carry no time and get
    252."""
    if periods_per_year is not None:
        return periods_per_year
    stamps = (
        [to_ns(t if t.utcoffset() is not None else t.replace(tzinfo=UTC)) for t in ts]
        if ts and all(isinstance(t, datetime) for t in ts)
        else []
    )
    return warn_annualization(resolve_periods_per_year(stamps), stacklevel=3)


def _index(value: Any, ts: Sequence[Any], name: str) -> int:
    if isinstance(value, datetime):
        for k, t in enumerate(ts):
            if t >= value:
                return k
        return len(ts)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative bar index or a datetime")
    return value


def walk_forward_filter(
    returns: Sequence[float | None],
    score: Sequence[float | None],
    ts: Sequence[Any],
    *,
    first_is_end: Any,
    step: int,
    holdout_start: Any = None,
    qs: Sequence[float] = DEFAULT_QS,
    signs: Sequence[int] = (1, -1),
    plateau: int = 1,
    hysteresis: float = 0.0,
    min_duration: int = 1,
    shift: int = 1,
    periods_per_year: int | None = None,
) -> WalkForwardResult:
    """Anchored (expanding) walk-forward that re-selects only the *filter* parameters.

    The first in-sample window is ``[0, first_is_end)`` (a bar count or a datetime: first bar at
    or after it); the OOS window is the next ``step`` bars, then the IS window grows to include
    it and the process repeats.  Selection (:func:`select_threshold`) sees only IS returns and
    scores, so perturbing OOS returns never changes any fold's choice.  The OOS filtered returns
    carry the mask state forward from the IS period (the mask is causal).  Bars from
    ``holdout_start`` on (index or datetime) are excluded entirely; keep them for
    :class:`Holdout`.  ``periods_per_year`` annualises the Sharpe ratios; ``None`` infers it
    from datetime ``ts`` (52 for weekly bars, 252 for daily bars or for bar numbers; daily bars
    on every day of the week get 252 and a :class:`UserWarning`, because a list of times cannot
    say whether they are a 7-day market or synthetic calendar days).
    """
    r = _returns(returns)
    n = len(r)
    if len(score) != n or len(ts) != n:
        raise ValueError("returns, score and ts must have equal length")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step must be an integer >= 1")
    periods_per_year = _clock(ts, periods_per_year)
    end = n if holdout_start is None else min(n, _index(holdout_start, ts, "holdout_start"))
    first = _index(first_is_end, ts, "first_is_end")
    if first < 30:
        raise ValueError("the first in-sample window needs at least 30 bars")
    if first + 1 > end:
        raise ValueError("no out-of-sample data: first_is_end is not before the end/holdout")
    rows: list[dict[str, object]] = []
    oos_r: list[float] = []
    oos_ts: list[Any] = []
    e = first
    while e < end:
        stop = min(e + step, end)
        chosen = select_threshold(
            r[:e], score[:e], qs=qs, signs=signs, plateau=plateau, hysteresis=hysteresis,
            min_duration=min_duration, shift=shift, periods_per_year=periods_per_year,
        )  # fmt: skip
        mask = filter_mask(
            score[:stop], sign=chosen["sign"], q=chosen["q"], hysteresis=hysteresis,
            min_duration=min_duration,
        )  # fmt: skip
        pos = _positions(mask, shift)[e:stop]
        seg = [v if p else 0.0 for v, p in zip(r[e:stop], pos, strict=True)]
        oos_r.extend(seg)
        oos_ts.extend(ts[e:stop])
        rows.append(
            {
                "fold": len(rows),
                "is_start": ts[0],
                "is_end": ts[e - 1],
                "oos_start": ts[e],
                "oos_end": ts[stop - 1],
                "sign": chosen["sign"],
                "q": chosen["q"],
                "is_sharpe": chosen["sharpe"],
                "oos_sharpe": sharpe_ratio(seg, periods_per_year),
            }
        )
        e = stop
    cols = ["fold", "is_start", "is_end", "oos_start", "oos_end", "sign", "q", "is_sharpe",
            "oos_sharpe"]  # fmt: skip
    folds = Table.from_rows(rows, cols, name="walk_forward_folds")
    chosen_q = [float(x) for x in folds["q"]]  # type: ignore[arg-type]
    chosen_sign = list(folds["sign"])
    mean_q = math.fsum(chosen_q) / len(chosen_q)
    pairs = list(zip(chosen_sign, chosen_q, strict=True))
    stability = {
        "q_mean": mean_q,
        "q_std": math.sqrt(math.fsum((x - mean_q) ** 2 for x in chosen_q) / len(chosen_q)),
        "q_range": max(chosen_q) - min(chosen_q),
        "sign_agreement": max(chosen_sign.count(s) for s in set(chosen_sign)) / len(chosen_sign),
        "n_changes": sum(a != b for a, b in zip(pairs, pairs[1:], strict=False)),
    }
    return WalkForwardResult(
        folds=folds,
        oos_returns=oos_r,
        oos_ts=oos_ts,
        stitched_sharpe=sharpe_ratio(oos_r, periods_per_year),
        threshold_stability=stability,
    )


# --------------------------------------------------------------------------- random benchmark


def _spells(mask: Sequence[bool]) -> tuple[list[int], list[int]]:
    """Run lengths of the on spells and the off spells."""
    on: list[int] = []
    off: list[int] = []
    run = 0
    prev = mask[0]
    for m in mask:
        if m == prev:
            run += 1
        else:
            (on if prev else off).append(run)
            prev, run = m, 1
    (on if prev else off).append(run)
    return on, off


def random_masks(
    exposure_mask: Sequence[bool], *, n: int, seed: int = 0, preserve: str = "spells"
) -> Iterator[list[bool]]:
    """Yield ``n`` random masks with exactly the real number of on bars (see the benchmark)."""
    if preserve not in ("spells", "exposure"):
        raise ValueError("preserve must be 'spells' or 'exposure'")
    base = [bool(m) for m in exposure_mask]
    if not base:
        raise ValueError("exposure_mask must not be empty")
    rng = random.Random(seed)
    on, off = _spells(base)
    for _ in range(n):
        if preserve == "exposure":
            mask = base[:]
            rng.shuffle(mask)
        else:
            a, b = on[:], off[:]
            rng.shuffle(a)
            rng.shuffle(b)
            mask = []
            current = rng.random() < 0.5 if (a and b) else bool(a)
            while a or b:
                source = a if current else b
                if source:
                    mask.extend([current] * source.pop())
                current = not current
            offset = rng.randrange(len(base))
            mask = mask[offset:] + mask[:offset]
        yield mask


def random_filter_benchmark(
    returns: Sequence[float | None],
    exposure_mask: Sequence[bool],
    *,
    n: int = 1000,
    seed: int = 0,
    preserve: str = "spells",
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """Compare a filter with random filters that are in the market equally often.

    ``returns`` are the *unfiltered* returns of what the filter gates (the strategy or the
    market): the real mask and every random mask are applied to them, with 0 out of the market.
    Returns that are already filtered (such as ``WalkForwardResult.oos_returns``) leave the
    random masks only the bars where the real filter was in, which pushes the percentile and the
    p-value toward the middle whatever the filter's skill.
    ``exposure_mask[t]`` is the *position* held during bar ``t`` (already shifted).  Each of the
    ``n`` random masks keeps the real number of in-market bars **exactly**:

    * ``preserve="exposure"``: a uniform random permutation of the real mask;
    * ``preserve="spells"``: the real on-spell and off-spell lengths are shuffled separately,
      interleaved, and the result rotated by a random offset, so persistence (mean spell
      length, up to boundary effects) matches the real filter.

    Returns ``real_sharpe``, ``percentile`` (0-100, share of random Sharpes <= real),
    ``p_value`` (one-sided, ``(1 + #random >= real) / (n + 1)``), ``real_exposure`` and
    ``random``: ``Table(i, sharpe, exposure)``.  An undefined (flat) Sharpe is ``None`` in the
    outputs and ranks as 0.0 in the percentile and p-value.  A filter that cannot beat
    equally-exposed random timing has no evidence of skill.
    """
    if preserve not in ("spells", "exposure"):
        raise ValueError("preserve must be 'spells' or 'exposure'")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    r = _returns(returns)
    if len(exposure_mask) != len(r) or not r:
        raise ValueError("returns and exposure_mask must be non-empty and of equal length")
    base = [bool(m) for m in exposure_mask]
    size = len(r)
    real = _mask_sharpe(r, base, periods_per_year)
    exposure = sum(base) / size
    sharpes: list[float | None] = []
    exposures: list[float] = []
    for mask in random_masks(base, n=n, seed=seed, preserve=preserve):
        sharpes.append(_mask_sharpe(r, mask, periods_per_year))
        exposures.append(sum(mask) / size)
    at_or_below = sum(_rank(s) <= _rank(real) for s in sharpes)
    at_or_above = sum(_rank(s) >= _rank(real) for s in sharpes)
    return {
        "real_sharpe": real,
        "real_exposure": exposure,
        "percentile": 100.0 * at_or_below / n,
        "p_value": (1 + at_or_above) / (n + 1),
        "random": Table(
            {"i": range(n), "sharpe": sharpes, "exposure": exposures}, name="random_filters"
        ),
    }


# --------------------------------------------------------------------------- holdout

_USED: dict[str, dict[str, Any]] = {}
_USE_LOCK = threading.Lock()

_HOLDOUT_SCHEMA = """
CREATE TABLE IF NOT EXISTS holdout_used (
    key TEXT PRIMARY KEY,
    used_at TEXT NOT NULL,
    result TEXT NOT NULL
)
"""


class HoldoutUsedError(RuntimeError):
    """The single-use holdout segment was already evaluated (in this process or, with a
    ``store``, in any earlier one)."""


def _store_path(store: str | os.PathLike[str] | Any) -> Path:
    """The file behind ``store``: a path as given, or ``<db>.holdout.sqlite`` next to the
    database of a :class:`~vietquant.research.study.Study` (anything with a ``path``)."""
    if isinstance(store, str | os.PathLike):
        return Path(store)
    db = Path(store.path)
    return db.with_name(db.name + ".holdout.sqlite")


def _store_lookup(path: Path, key: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(_HOLDOUT_SCHEMA)
        row = conn.execute("SELECT result FROM holdout_used WHERE key = ?", (key,)).fetchone()
    return None if row is None else json.loads(row[0])


def _store_claim(path: Path, key: str, result: dict[str, Any]) -> None:
    """Record the single use; the primary key makes concurrent processes race safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(_HOLDOUT_SCHEMA)
        try:
            with conn:
                conn.execute(
                    "INSERT INTO holdout_used (key, used_at, result) VALUES (?, ?, ?)",
                    (key, datetime.now(UTC).isoformat(timespec="seconds"), json.dumps(result)),
                )
        except sqlite3.IntegrityError:
            raise HoldoutUsedError(
                "this holdout was already evaluated; it cannot be reused"
            ) from None


class Holdout:
    """A final holdout you may evaluate exactly once.

    Pass the full ``returns``/``score`` series and ``start`` (bar index or datetime in ``ts``);
    :meth:`evaluate` runs one frozen filter on bars ``>= start`` (the mask warms up on the
    earlier bars) and records the result.  A second call -- on this object *or* any other
    ``Holdout`` built from identical data and ``start`` -- raises :class:`HoldoutUsedError`;
    re-testing a holdout until it looks good turns it into training data.

    Without ``store`` the record lives in process memory, so a restarted notebook, CLI or MCP
    server may evaluate again.  ``store`` makes the single use durable: a file path (a small
    SQLite file, created on first use) or a :class:`~vietquant.research.study.Study`, whose
    sibling file ``<study db>.holdout.sqlite`` is used.  Every process that passes the same
    ``store`` shares the record. The identity is the realised return segment and its dates,
    never the candidate scores or warm-up. A ``Holdout`` is used when either the process or
    the store says so. Pre-v2 keys are recognised for the original inputs only.
    """

    def __init__(
        self,
        returns: Sequence[float | None],
        score: Sequence[float | None],
        ts: Sequence[Any],
        *,
        start: Any,
        store: str | os.PathLike[str] | Any = None,
    ) -> None:
        r = _returns(returns)
        if len(score) != len(r) or len(ts) != len(r):
            raise ValueError("returns, score and ts must have equal length")
        self._start = _index(start, ts, "start")
        if not 0 <= self._start < len(r):
            raise ValueError("start must fall inside the series")
        self._r = r
        self._score = list(score)
        self._ts = tuple(ts)
        dates = tuple(
            t.astimezone(UTC) if isinstance(t, datetime) and t.utcoffset() is not None else t
            for t in ts[self._start :]
        )
        self._key = "v2:" + hashlib.sha256(repr((r[self._start :], dates)).encode()).hexdigest()
        # v1 included the score. Keep its exact digest as attribution, not as the new key.
        self._legacy = hashlib.sha256(repr((r, self._score, self._start)).encode()).hexdigest()
        self._store = None if store is None else _store_path(store)

    @property
    def used(self) -> bool:
        return self._lookup() is not None

    def _lookup(self) -> dict[str, Any] | None:
        found = _USED.get(self._key)
        if found is None and self._store is not None:
            found = _store_lookup(self._store, self._key) or _store_lookup(
                self._store, self._legacy
            )
        return found

    @property
    def result(self) -> dict[str, Any] | None:
        """Only the original scorer can retrieve its result, even if the segment was spent."""
        found = self._lookup()
        if found is None or found.get("scorer", self._legacy) != self._legacy:
            return None
        return dict(found)

    def evaluate(
        self,
        *,
        sign: int,
        q: float,
        hysteresis: float = 0.0,
        min_duration: int = 1,
        shift: int = 1,
        periods_per_year: int | None = None,
    ) -> dict[str, Any]:
        """Score the filter once on the holdout bars.  ``periods_per_year`` annualises the
        Sharpe ratio and return; ``None`` infers it from datetime ``ts`` as
        :func:`walk_forward_filter` does (with its warning for daily bars on every day)."""
        if self.used:
            raise HoldoutUsedError("this holdout was already evaluated; it cannot be reused")
        periods_per_year = _clock(self._ts, periods_per_year)
        _check_params(
            sign=sign, q=q, hysteresis=hysteresis, min_duration=min_duration, shift=shift,
            ppy=periods_per_year,
        )  # fmt: skip
        pos = _positions(
            filter_mask(
                self._score, sign=sign, q=q, hysteresis=hysteresis, min_duration=min_duration
            ),
            shift,
        )[self._start :]
        seg = self._r[self._start :]
        kept = list(compress(seg, pos))
        result = {
            "sharpe": _mask_sharpe(seg, pos, periods_per_year),
            "ann_return": math.fsum(kept) / len(seg) * periods_per_year,
            "exposure": len(kept) / len(seg),
            "n_switches": _switches(pos),
            "n_bars": len(seg),
            "sign": sign,
            "q": q,
            "scorer": self._legacy,
            "hysteresis": hysteresis,
            "min_duration": min_duration,
            "shift": shift,
            "periods_per_year": periods_per_year,
        }
        with _USE_LOCK:
            if self._key in _USED:
                raise HoldoutUsedError("this holdout was already evaluated; it cannot be reused")
            if self._store is not None:
                _store_claim(self._store, self._key, result)
            _USED[self._key] = result
        return dict(result)
