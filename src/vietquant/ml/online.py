"""Scheduled retraining, a content-addressed model registry and online signal serving.

The research loop (:func:`~vietquant.ml.fit_predict_walk_forward`) and the live loop are the same
computation here, so a live signal is exactly the backtested one:

* :class:`RollingPlan` fixes the schedule: models are trained on the last ``train_window``
  timeline bars before a block, predict the next ``step`` bars, and training labels must have
  ended ``embargo`` bars before the block (``horizon`` is the label length in bars, and a
  ``label_end_<h>`` column of the panel gives each label's real per-symbol end).  Blocks
  start at timeline ordinal ``train_window``, ``train_window + step`` ...: the grid is anchored
  at the first timestamp of the data, so a live provider must return the history from the same
  origin.
* :class:`OnlineManager` owns the plan, the panel and the model recipe.
  :meth:`~OnlineManager.simulate` runs the schedule over history and returns the same predictions as
  ``fit_predict_walk_forward(min_train=train_window, test_size=step,
  train_size=train_window, ...)``
  (bitwise; tested).  :meth:`~OnlineManager.routine` is the live call: given ``now`` it takes only
  rows visible at ``now`` (``available_at <= now``, ``ts <= now``), trains the block's model once
  when the first bar of a block arrives (training rows must also be available at the block's
  first timestamp), and returns predictions for rows not served before.  A model trained when
  block ``a`` opens serves the whole block, so training at T and trading from T+1 follows from
  the engine's next-bar execution.
* :class:`ModelRegistry` stores fitted pipelines under a SHA-256 of everything that determines
  them (training matrix bytes, model identity, scaler, features, label), with a JSON sidecar of
  the feature spec and train window.  Fitting the same data twice (a re-run of ``simulate``,
  a tuned strategy replayed on the same signals) is a cache hit.  On disk the model is a pickle;
  its SHA-256 is verified before loading, but only point a registry at a directory you trust.

Limits: ``available_at`` is the time a row's features became known (default ``ts``).  Labels are
purged by their ``label_end_<h>`` column when the panel has one (``horizon`` is a floor), else by
``horizon`` timeline bars, which a panel with a halted symbol refuses (see
:func:`vietquant.ml.cv.sample_windows`).  The timeline of ``routine`` is the distinct
timestamps visible at ``now``, which equals the full-history timeline unless rows arrive late
for a timestamp no other row has.  Publishing signals on the runtime bus is left to the caller.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from bisect import bisect_left, bisect_right, insort
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vietquant.ml.cv import Split
from vietquant.ml.models import (
    ModelFactory,
    WalkForwardResult,
    _finite,
    _Run,
    _Trained,
    _walk_forward,
)
from vietquant.tables import Table

PanelSource = Table | Callable[[datetime], Table]


class ModelRegistry:
    """Content-addressed store of fitted pipelines (memory, optionally mirrored to ``path``).

    Used as the fit cache of :class:`OnlineManager`; ``get``/``keys``/``entries`` inspect it.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = None if path is None else Path(path)
        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
        self._memory: dict[str, Any] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.fits = 0

    def keys(self) -> list[str]:
        found = set(self._memory)
        if self.path is not None:
            found |= {p.stem for p in self.path.glob("*.json")}
        return sorted(found)

    def meta(self, key: str) -> dict[str, Any]:
        if key in self._meta:
            return dict(self._meta[key])
        if self.path is not None and (self.path / f"{key}.json").exists():
            return json.loads((self.path / f"{key}.json").read_text(encoding="utf-8"))
        raise KeyError(key)

    def get(self, key: str) -> Any:
        """The fitted pipeline stored under ``key`` (``KeyError`` when absent)."""
        if key in self._memory:
            return self._memory[key]
        if self.path is None or not (self.path / f"{key}.pkl").exists():
            raise KeyError(key)
        blob = (self.path / f"{key}.pkl").read_bytes()
        expected = json.loads((self.path / f"{key}.json").read_text(encoding="utf-8"))
        if hashlib.sha256(blob).hexdigest() != expected["model_sha256"]:
            raise ValueError(f"registry entry {key[:12]} is corrupt: model hash mismatch")
        fitted = pickle.loads(blob)
        self._memory[key] = fitted
        self._meta[key] = expected
        return fitted

    def put(self, key: str, fitted: Any, meta: dict[str, Any]) -> None:
        blob = pickle.dumps(fitted, protocol=pickle.HIGHEST_PROTOCOL)
        record = {
            **meta,
            "key": key,
            "model_sha256": hashlib.sha256(blob).hexdigest(),
            "created": datetime.now(UTC).isoformat(),
        }
        self._memory[key] = fitted
        self._meta[key] = record
        if self.path is not None:
            (self.path / f"{key}.pkl").write_bytes(blob)
            (self.path / f"{key}.json").write_text(
                json.dumps(record, sort_keys=True, indent=1), encoding="utf-8"
            )

    def __call__(self, key: str, meta: dict[str, Any], build: Callable[[], Any]) -> Any:
        """Return the stored pipeline for ``key`` or ``build()`` and store it."""
        try:
            fitted = self.get(key)
        except KeyError:
            fitted = build()
            self.put(key, fitted, meta)
            self.fits += 1
            return fitted
        self.hits += 1
        return fitted

    def entries(self) -> Table:
        """One row per stored model: key, train window, rows, model identity."""
        rows = [self.meta(k) for k in self.keys()]
        return Table.from_rows(
            rows,
            ["key", "train_start", "train_end", "train_rows", "model", "scaler", "created"],
            name="models",
        )


@dataclass(frozen=True, slots=True)
class RollingPlan:
    """Retraining schedule in timeline bars: ``train_window`` of history, refit every ``step``.

    ``horizon`` is the label length in bars (rows whose label ends within ``embargo`` bars of a
    block start are not trained on); the first block starts at ordinal ``train_window``.
    """

    train_window: int
    step: int
    horizon: int
    embargo: int = 0

    def __post_init__(self) -> None:
        for name, low in (("train_window", 1), ("step", 1), ("horizon", 0), ("embargo", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{name} must be an integer >= {low}")

    def block_start(self, ordinal: int) -> int | None:
        """Start ordinal of the block containing ``ordinal`` (``None`` before the first)."""
        if ordinal < self.train_window:
            return None
        return self.train_window + (ordinal - self.train_window) // self.step * self.step


class OnlineManager:
    """Retrain on schedule and serve predictions; see the module docs for the contract.

    ``panel`` is a long feature panel (``symbol, ts, features..., label``) or a callable
    ``now -> panel`` for live use.  ``available_at`` names an optional datetime column.  The
    remaining arguments mean what they do in :func:`~vietquant.ml.fit_predict_walk_forward`.
    """

    def __init__(
        self,
        plan: RollingPlan,
        panel: PanelSource,
        features: list[str],
        label: str,
        model_factory: ModelFactory,
        *,
        registry: ModelRegistry | None = None,
        scaler: Any = None,
        sample_weight: str | None = None,
        recency_half_life: float | None = None,
        pooled: bool = True,
        min_rows: int = 30,
        available_at: str | None = None,
    ) -> None:
        self.plan, self.registry = plan, registry
        self._source = panel
        self._features, self._label, self._factory = list(features), label, model_factory
        self._opts: dict[str, Any] = {
            "scaler": scaler,
            "sample_weight": sample_weight,
            "recency_half_life": recency_half_life,
            "pooled": pooled,
            "min_rows": min_rows,
            "available_at": available_at,
        }
        self._avail = available_at
        if isinstance(panel, Table):
            _ = self._run(panel).windows  # fail on a bad panel/recipe now, not at the first call
        self._reset()

    def _reset(self) -> None:
        self._panel: Table | None = None
        self._order: list[int] = []
        self._keys: list[datetime] = []
        self._ptr = 0
        self._stamps: list[datetime] = []
        self._stamp_set: set[datetime] = set()
        self._trained: dict[int, _Trained] = {}
        self._last_key: datetime | None = None

    def _run(self, panel: Table) -> _Run:
        return _Run(
            panel,
            self._features,
            self._label,
            self._factory,
            horizon=self.plan.horizon,
            label_end=None,
            **self._opts,
        )

    def _table(self, now: datetime | None) -> Table:
        if isinstance(self._source, Table):
            return self._source
        if now is None:
            raise ValueError("a panel provider needs a time: pass end to simulate()")
        return self._source(now)

    def _keys_of(self, panel: Table) -> list[datetime]:
        ts = panel["ts"]
        if any(not isinstance(t, datetime) for t in ts):
            raise ValueError("column 'ts' must hold datetimes without gaps (None)")
        if self._avail is None:
            return list(ts)  # type: ignore[arg-type]
        avail = panel[self._avail]
        if any(not isinstance(t, datetime) for t in avail):
            raise ValueError(f"{self._avail!r} must hold datetimes without gaps (None)")
        return [max(t, a) for t, a in zip(ts, avail, strict=True)]  # type: ignore[type-var]

    # ------------------------------------------------------------------ simulate

    def simulate(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> WalkForwardResult:
        """Predictions for ``start <= ts <= end`` as the schedule would have produced them.

        Identical to :func:`~vietquant.ml.fit_predict_walk_forward` with ``min_train=train_window,
        test_size=step, train_size=train_window`` on the same data (blocks that do not touch the
        range are not trained).  Data after ``end`` is dropped before anything is fitted.
        """
        full = self._table(end)
        if end is not None:
            keep = [i for i, k in enumerate(self._keys_of(full)) if k <= end]
            if len(keep) != len(full):
                full = Table({c: [full[c][i] for i in keep] for c in full.columns}, name=full.name)
        run = self._run(full)
        stamps = run.windows.stamps

        def skip(split: Split) -> bool:
            before = start is not None and stamps[split.test_end] < start
            after = end is not None and stamps[split.test_start] > end
            return before or after

        result = _walk_forward(
            run,
            min_train=self.plan.train_window,
            test_size=self.plan.step,
            embargo=self.plan.embargo,
            train_size=self.plan.train_window,
            skip=skip,
            cache=self.registry,
        )
        if start is None and end is None:
            return result
        pred = result.predictions
        rows = [
            i
            for i, t in enumerate(pred["ts"])
            if (start is None or t >= start) and (end is None or t <= end)  # type: ignore[operator]
        ]
        trimmed = Table({c: [pred[c][i] for i in rows] for c in pred.columns}, name=pred.name)
        return WalkForwardResult(trimmed, result.folds, result.importance)

    # ------------------------------------------------------------------ live

    def _prepare(self, panel: Table) -> None:
        if panel is self._panel and len(panel) == len(self._order):
            return
        keys = self._keys_of(panel)
        order = sorted(range(len(panel)), key=lambda i: (keys[i], i))
        self._panel, self._order = panel, order
        self._keys = [keys[i] for i in order]
        self._ptr = 0 if self._last_key is None else bisect_right(self._keys, self._last_key)
        self._stamps, self._stamp_set = [], set()
        for i in order[: self._ptr]:
            self._note(panel["ts"][i])  # type: ignore[arg-type]
        self._trained = {} if self._ptr == 0 else self._trained

    def _note(self, ts: datetime) -> None:
        if ts not in self._stamp_set:
            self._stamp_set.add(ts)
            insort(self._stamps, ts)

    def routine(self, now: datetime) -> Table:
        """Serve the rows that became visible since the last call (columns of ``predictions``).

        Trains a block's model on first use, with only rows visible at ``now``; returns an
        empty table when nothing new is predictable (before the first block, or all rows
        abstained).  Calling it again with the same ``now`` returns nothing new.
        """
        panel = self._table(now)
        self._prepare(panel)
        upto = bisect_right(self._keys, now)
        fresh = self._order[self._ptr : upto]
        empty = {"symbol": [], "ts": [], "fold": [], "prediction": [], self._label: []}
        if not fresh:
            return Table(empty, name="signals")
        ts_col = panel["ts"]
        for i in fresh:
            self._note(ts_col[i])  # type: ignore[arg-type]
        self._last_key = self._keys[upto - 1]
        self._ptr = upto
        fresh.sort(key=lambda i: (ts_col[i], i))  # type: ignore[arg-type,return-value]
        by_block: dict[int, list[int]] = {}
        for i in fresh:
            block = self.plan.block_start(bisect_left(self._stamps, ts_col[i]))  # type: ignore[arg-type]
            if block is not None:
                by_block.setdefault(block, []).append(i)
        out = empty
        small = Table({c: [panel[c][i] for i in fresh] for c in panel.columns}, name=panel.name)
        position = {i: n for n, i in enumerate(fresh)}
        run_new = self._run(small)
        for block in sorted(by_block):
            trained = self._trained.get(block) or self._train_block(block, panel, upto)
            rows = [position[i] for i in by_block[block]]
            predicted = run_new.predict(trained, [r for r in rows if run_new.usable(r)])
            fold = (block - self.plan.train_window) // self.plan.step
            for r in rows:
                value = predicted.get(r)
                if value is None or not _finite(value):
                    continue
                out["symbol"].append(small["symbol"][r])
                out["ts"].append(small["ts"][r])
                out["fold"].append(fold)
                out["prediction"].append(value)
                label = small[self._label][r]
                out[self._label].append(label if _finite(label) else None)
        return Table(out, name="signals")

    def _train_block(self, block: int, panel: Table, upto: int) -> _Trained:
        visible = sorted(self._order[:upto])  # panel order, so training row order matches
        view = Table({c: [panel[c][i] for i in visible] for c in panel.columns}, name=panel.name)
        run = self._run(view)
        start, end = run.windows.start, run.windows.end
        lo = max(0, block - self.plan.train_window)
        cutoff = block - self.plan.embargo
        train = sorted(
            (i for i in range(len(view)) if lo <= start[i] < block and end[i] < cutoff),
            key=lambda i: (start[i], i),
        )
        split = Split(
            (block - self.plan.train_window) // self.plan.step,
            tuple(train),
            (),
            block,
            block + self.plan.step - 1,
            0,
            0,
        )
        usable, _ = run.select(split)
        trained = run.fit(split, usable, (), require_test=False, cache=self.registry)
        self._trained[block] = trained
        return trained


__all__ = ["ModelRegistry", "OnlineManager", "RollingPlan"]
