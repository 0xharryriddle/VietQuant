"""``MLSignalStrategy``: trade precomputed out-of-sample predictions in the bar engine.

Causality: a prediction stamped ``ts`` was computed from information available at the close of
the bar at ``ts`` (that is what :func:`~vietquant.ml.models.fit_predict_walk_forward` produces),
and the strategy uses it at exactly that bar only.  Orders go through the engine, which
executes them no earlier than the next bar.  Predictions stamped at a time with no bar are never
used, and nothing is looked up from the future.  The strategy cannot tell whether the
predictions themselves are honest: feed it walk-forward output, not in-sample fits.

Modes: ``threshold`` (per symbol: long when ``prediction > threshold``, short when
``< -threshold`` unless ``long_only``, else flat; equal capital per universe symbol) and
``rank`` (cross-sectional: long the ``top`` highest, short the ``bottom`` lowest of the
timestamp's predictions, dollar-neutral when ``bottom > 0``).
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import to_ns
from vietquant.tables import Table

_MODES = ("threshold", "rank")


def _timestamp_ns(value: object, where: str) -> int:
    if isinstance(value, datetime):
        return to_ns(value)
    if isinstance(value, str):
        try:
            return to_ns(datetime.fromisoformat(value))
        except ValueError:
            raise ValueError(f"{where}: invalid ISO-8601 timestamp with offset {value!r}") from None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError(f"{where}: timestamp must be a datetime, ISO string or integer ns")


def _index(
    rows: Sequence[tuple[object, object, object]],
) -> tuple[dict[int, dict[str, float]], str]:
    by_ts: dict[int, dict[str, float]] = {}
    digest = hashlib.sha256()
    for n, (symbol, ts, value) in enumerate(rows):
        where = f"predictions row {n}"
        if not isinstance(symbol, str) or not symbol:
            raise ValueError(f"{where}: symbol must be a non-empty string")
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            raise ValueError(f"{where}: prediction must be a number")
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{where}: prediction {value!r} is not a number") from None
        if not math.isfinite(number):
            raise ValueError(f"{where}: prediction must be finite")
        t = _timestamp_ns(ts, where)
        slot = by_ts.setdefault(t, {})
        if symbol in slot:
            raise ValueError(f"{where}: duplicate prediction for {symbol} at {ts}")
        slot[symbol] = number
        digest.update(f"{symbol}|{t}|{number!r};".encode())
    if not by_ts:
        raise ValueError("predictions must not be empty")
    return by_ts, digest.hexdigest()


def _load_file(path: str) -> list[tuple[object, object, object]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"symbol", "ts", "prediction"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"predictions_file is missing column(s): {', '.join(sorted(missing))}")
        return [(r["symbol"], r["ts"], r["prediction"]) for r in reader]


class MLSignalStrategy(Strategy):
    """Trade precomputed out-of-sample predictions (``symbol, ts, prediction``) bar by bar."""

    name = "ml_signal"

    def __init__(
        self,
        predictions: Table | Sequence[Mapping[str, Any]] | None = None,
        predictions_file: str | None = None,
        mode: str = "threshold",
        threshold: float = 0.0,
        top: int = 1,
        bottom: int = 0,
        gross: float = 0.95,
        long_only: bool = True,
        symbols: Sequence[str] | None = None,
    ) -> None:
        if (predictions is None) == (predictions_file is None):
            raise ValueError("give exactly one of predictions or predictions_file")
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {', '.join(_MODES)}")
        if not (math.isfinite(threshold) and threshold >= 0):
            raise ValueError("threshold must be finite and >= 0")
        if not (math.isfinite(gross) and gross > 0):
            raise ValueError("gross must be positive and finite")
        for key, value, low in (("top", top, 1), ("bottom", bottom, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{key} must be an integer >= {low}")
        if predictions_file is not None:
            rows = _load_file(predictions_file)
        elif isinstance(predictions, Table):
            for column in ("symbol", "ts", "prediction"):
                if column not in predictions:
                    raise ValueError(f"predictions table is missing column {column!r}")
            rows = list(
                zip(
                    predictions["symbol"], predictions["ts"], predictions["prediction"], strict=True
                )
            )
        else:
            rows = [(r.get("symbol"), r.get("ts"), r.get("prediction")) for r in predictions or ()]
        self._by_ts, digest = _index(rows)
        super().__init__(
            predictions_file=predictions_file,
            predictions_sha256=digest,
            mode=mode,
            threshold=threshold,
            top=top,
            bottom=bottom,
            gross=gross,
            long_only=long_only,
            symbols=None if symbols is None else list(symbols),
        )
        self._mode, self._threshold = mode, threshold
        self._top, self._bottom, self._gross, self._long_only = top, bottom, gross, long_only
        self._selection = None if symbols is None else tuple(symbols)
        self._universe: tuple[str, ...] = ()
        self._state: dict[str, int] = {}
        self._last_weights: dict[str, float] | None = None

    def on_start(self, ctx: Context) -> None:
        chosen = self._selection if self._selection is not None else ctx.symbols
        unknown = sorted(set(chosen) - set(ctx.symbols))
        if unknown:
            raise ValueError(f"unknown symbols: {', '.join(unknown)}")
        self._universe = tuple(chosen)
        self._state = {}
        self._last_weights = None

    def on_bar(self, ctx: Context) -> None:
        today = self._by_ts.get(ctx.ts_ns)
        if not today:
            return
        scores = {s: today[s] for s in self._universe if s in today}
        if self._mode == "threshold":
            self._threshold_orders(ctx, scores)
        else:
            self._rank_orders(ctx, scores)

    def _threshold_orders(self, ctx: Context, scores: Mapping[str, float]) -> None:
        for symbol, score in scores.items():
            if score > self._threshold:
                target = 1
            elif score < -self._threshold and not self._long_only:
                target = -1
            else:
                target = 0
            if target != self._state.get(symbol, 0):
                self._state[symbol] = target
                ctx.order_target_percent(symbol, target * self._gross / len(self._universe))

    def _rank_orders(self, ctx: Context, scores: Mapping[str, float]) -> None:
        if len(scores) < self._top + self._bottom:
            return
        ranked = sorted(scores, key=lambda s: (scores[s], s))
        leg = self._gross / 2 if self._bottom else self._gross
        weights = {s: leg / self._top for s in ranked[-self._top :]}
        if self._bottom:
            weights |= {s: -leg / self._bottom for s in ranked[: self._bottom]}
        if weights != self._last_weights:
            self._last_weights = weights
            ctx.rebalance(weights)


def register_ml_signal() -> None:
    """Make ``ml_signal`` resolvable by name (lab configs, ``build_strategy``).  Idempotent."""
    from vietquant.plugins import register_strategy, strategies

    if "ml_signal" not in strategies:
        register_strategy("ml_signal", MLSignalStrategy)
