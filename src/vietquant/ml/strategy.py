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
timestamp's predictions, dollar-neutral when ``bottom > 0``) and ``topk_drop`` (Qlib's
low-turnover rotation, see :class:`MLSignalStrategy`).  Predictions come from a table/file or,
with ``signal_source="online"``, from an :class:`~vietquant.ml.online.OnlineManager`.
"""

from __future__ import annotations

import csv
import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Fill, Side, from_ns, to_ns
from vietquant.tables import Table

_MODES = ("threshold", "rank", "topk_drop")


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


def _slots(best_first: Sequence[str], n: int, buffer: int, held: set[str]) -> list[str]:
    """The ``n`` names to hold from a ranking (best first) with a hysteresis ``buffer``.

    Names in ``held`` that still rank within ``n + buffer`` keep a slot (best first, at most
    ``n``); the free slots go to the best ranked names not kept."""
    if not buffer:
        return list(best_first[:n])
    kept = [s for s in best_first[: n + buffer] if s in held][:n]
    chosen = set(kept)
    return kept + [s for s in best_first if s not in chosen][: n - len(kept)]


def _capped(
    previous: Mapping[str, float], target: Mapping[str, float], cap: float
) -> dict[str, float]:
    """Move from ``previous`` toward ``target`` so that the bought and the sold weight are each
    at most ``cap``.

    Every weight covers the same fraction of its way; a weight that reaches zero is dropped."""
    names = set(previous) | set(target)
    deltas = [target.get(s, 0.0) - previous.get(s, 0.0) for s in names]
    move = max(math.fsum(d for d in deltas if d > 0), -math.fsum(d for d in deltas if d < 0))
    if move <= cap:
        return dict(target)
    k = cap / move
    mixed = {
        s: previous.get(s, 0.0) + k * (target.get(s, 0.0) - previous.get(s, 0.0)) for s in names
    }
    return {s: w for s, w in mixed.items() if w != 0.0}


class MLSignalStrategy(Strategy):
    """Trade precomputed out-of-sample predictions (``symbol, ts, prediction``) bar by bar.

    ``signal_source="table"`` (default) reads ``predictions`` / ``predictions_file``;
    ``signal_source="online"`` asks an :class:`~vietquant.ml.online.OnlineManager` (``online=``)
    for the rows visible at each bar's timestamp and uses those stamped exactly at that bar, so
    the model is retrained on schedule inside the backtest with only data available then.

    ``mode="topk_drop"`` is Qlib's ``TopkDropoutStrategy``: hold ``top`` names with equal
    weight ``gross / top``; each scoring bar swap out at most ``n_drop`` of the held names that
    rank worst among the held names and the best ``n_drop`` new candidates.  Turnover is
    therefore capped at ``2 * n_drop / top`` of the book per bar and is zero while the ranking
    is static.  A held name is only sold once ``hold_bars`` bars have passed since its buy
    *filled*; set it to at least the market's settlement days (VN T+2: 2, [unverified], and
    keep it configurable).  With ``only_tradable`` a candidate buy is skipped when the current
    bar is locked up (open = high = low = close above the previous close) and a sell when
    locked down; the engine still applies the real venue state at execution.
    ``method_buy`` / ``method_sell`` ``"random"`` pick candidates by a ``seed``-ed draw instead
    of by score; ``rebalance_every`` acts on every N-th scoring bar.

    ``prediction="probability"`` reads predictions as ``P(up)`` from a classifier: ``threshold``
    mode sizes each position by the López de Prado bet size ``m = erf(z / sqrt 2)`` with
    ``z = (p - 0.5) / sqrt(p (1 - p))``, rounded to ``size_step`` (a coarse grid avoids
    re-trading on tiny changes, ``|m| <= threshold`` is flat); ``topk_drop`` only buys names with
    ``p > 0.5`` and sizes each buy by ``m``.  ``rank`` mode just ranks.

    Two optional turnover controls apply to ``mode="rank"`` (both off by default, which keeps the
    plain behaviour).  ``buffer`` is a hysteresis band: a name already in the portfolio is kept
    until its rank falls beyond ``top + buffer`` (``bottom + buffer`` for a short), the kept names
    take the slots first (best rank first, at most ``top``), and the free slots go to the best
    ranked names not kept.  ``max_turnover`` caps the one-way turnover of a rebalance: the
    larger of the fraction of the book bought and the fraction sold (the sums of the positive and
    of the negative weight changes), so replacing a fully invested book at once is 1.0 and so is
    building one from cash (Qlib's ``TopkDropoutStrategy`` trades ``Drop / K`` each way).  When
    the move to the new targets is larger, every weight moves the same fraction of the way, so
    the book converges to the targets over several rebalances.
    With either control on, only names whose target weight changed are traded (no drift
    re-balancing of unchanged names), so the cap holds for the orders that are sent.
    """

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
        n_drop: int = 1,
        hold_bars: int = 1,
        only_tradable: bool = True,
        method_buy: str = "top",
        method_sell: str = "bottom",
        rebalance_every: int = 1,
        seed: int = 0,
        signal_source: str = "table",
        online: Any = None,
        prediction: str = "return",
        size_step: float = 0.1,
        buffer: int = 0,
        max_turnover: float | None = None,
    ) -> None:
        if signal_source not in ("table", "online"):
            raise ValueError("signal_source must be 'table' or 'online'")
        if signal_source == "online":
            if online is None or predictions is not None or predictions_file is not None:
                raise ValueError("signal_source='online' needs online= and no predictions")
        elif online is not None or (predictions is None) == (predictions_file is None):
            raise ValueError("give exactly one of predictions or predictions_file")
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {', '.join(_MODES)}")
        if not (math.isfinite(threshold) and threshold >= 0):
            raise ValueError("threshold must be finite and >= 0")
        if not (math.isfinite(gross) and gross > 0):
            raise ValueError("gross must be positive and finite")
        for key, value, low in (
            ("top", top, 1),
            ("bottom", bottom, 0),
            ("n_drop", n_drop, 0),
            ("hold_bars", hold_bars, 1),
            ("rebalance_every", rebalance_every, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{key} must be an integer >= {low}")
        if mode == "topk_drop" and n_drop > top:
            raise ValueError("n_drop must not exceed top")
        if method_buy not in ("top", "random") or method_sell not in ("bottom", "random"):
            raise ValueError("method_buy is top|random and method_sell is bottom|random")
        if prediction not in ("return", "probability"):
            raise ValueError("prediction must be 'return' or 'probability'")
        if not (math.isfinite(size_step) and 0 < size_step <= 1):
            raise ValueError("size_step must lie in (0, 1]")
        if isinstance(buffer, bool) or not isinstance(buffer, int) or buffer < 0:
            raise ValueError("buffer must be an integer >= 0")
        if max_turnover is not None and not (
            isinstance(max_turnover, int | float)
            and not isinstance(max_turnover, bool)
            and math.isfinite(max_turnover)
            and max_turnover > 0
        ):
            raise ValueError("max_turnover must be a positive finite number or None")
        if (buffer or max_turnover is not None) and mode != "rank":
            raise ValueError("buffer and max_turnover apply to mode='rank'")
        self._online = online
        digest = ""
        self._by_ts: dict[int, dict[str, float]] = {}
        if signal_source == "table":
            if predictions_file is not None:
                rows = _load_file(predictions_file)
            elif isinstance(predictions, Table):
                for column in ("symbol", "ts", "prediction"):
                    if column not in predictions:
                        raise ValueError(f"predictions table is missing column {column!r}")
                rows = list(
                    zip(
                        predictions["symbol"],
                        predictions["ts"],
                        predictions["prediction"],
                        strict=True,
                    )
                )
            else:
                rows = [
                    (r.get("symbol"), r.get("ts"), r.get("prediction")) for r in predictions or ()
                ]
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
            n_drop=n_drop,
            hold_bars=hold_bars,
            only_tradable=only_tradable,
            method_buy=method_buy,
            method_sell=method_sell,
            rebalance_every=rebalance_every,
            seed=seed,
            signal_source=signal_source,
            prediction=prediction,
            size_step=size_step,
            **({"buffer": buffer} if buffer else {}),
            **({"max_turnover": float(max_turnover)} if max_turnover is not None else {}),
        )
        self._mode, self._threshold = mode, threshold
        self._top, self._bottom, self._gross, self._long_only = top, bottom, gross, long_only
        self._n_drop, self._hold, self._only_tradable = n_drop, hold_bars, only_tradable
        self._method_buy, self._method_sell = method_buy, method_sell
        self._every, self._seed = rebalance_every, seed
        self._probability, self._size_step = prediction == "probability", size_step
        self._buffer = buffer
        self._cap = None if max_turnover is None else float(max_turnover)
        self._selection = None if symbols is None else tuple(symbols)
        self._universe: tuple[str, ...] = ()
        self._state: dict[str, float] = {}
        self._last_weights: dict[str, float] | None = None
        self._book: dict[str, int | None] = {}
        self._clock = -1
        self._scored = 0
        self._rng = random.Random(seed)

    def on_start(self, ctx: Context) -> None:
        chosen = self._selection if self._selection is not None else ctx.symbols
        unknown = sorted(set(chosen) - set(ctx.symbols))
        if unknown:
            raise ValueError(f"unknown symbols: {', '.join(unknown)}")
        self._universe = tuple(chosen)
        self._state = {}
        self._last_weights = None
        self._book = {}
        self._clock, self._scored = -1, 0
        self._rng = random.Random(self._seed)

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        # fills of bar t are processed before on_bar(t), so the fill bar is clock + 1
        if fill.side is Side.BUY and self._book.get(fill.symbol, 0) is None:
            self._book[fill.symbol] = self._clock + 1

    def _scores(self, ctx: Context) -> dict[str, float]:
        if self._online is not None:
            signals = self._online.routine(from_ns(ctx.ts_ns))
            return {
                s: float(p)
                for s, t, p in zip(
                    signals["symbol"], signals["ts"], signals["prediction"], strict=True
                )
                if s in self._universe and to_ns(t) == ctx.ts_ns  # type: ignore[arg-type]
            }
        today = self._by_ts.get(ctx.ts_ns)
        return {s: today[s] for s in self._universe if s in today} if today else {}

    def on_bar(self, ctx: Context) -> None:
        self._clock += 1
        scores = self._scores(ctx)
        if not scores:
            return
        if self._mode == "threshold":
            self._threshold_orders(ctx, scores)
        elif self._mode == "rank":
            self._rank_orders(ctx, scores)
        else:
            self._scored += 1
            if (self._scored - 1) % self._every == 0:
                self._topk_orders(ctx, scores)

    def _bet(self, p: float) -> float:
        """Signed bet size from ``P(up) = p`` via :mod:`vietquant.ml.sizing` (p in [0, 1])."""
        from vietquant.ml.sizing import bet_size_probability

        return bet_size_probability(p)

    def _discrete(self, size: float) -> float:
        from vietquant.ml.sizing import discretize_signal

        return float(discretize_signal(size, self._size_step))

    def _threshold_orders(self, ctx: Context, scores: Mapping[str, float]) -> None:
        for symbol, score in scores.items():
            if self._probability:
                m = self._bet(score)
                if abs(m) <= self._threshold or (m < 0 and self._long_only):
                    target = 0.0
                else:
                    target = self._discrete(m)
            elif score > self._threshold:
                target = 1.0
            elif score < -self._threshold and not self._long_only:
                target = -1.0
            else:
                target = 0.0
            if target != self._state.get(symbol, 0.0):
                self._state[symbol] = target
                ctx.order_target_percent(symbol, target * self._gross / len(self._universe))

    def _rank_orders(self, ctx: Context, scores: Mapping[str, float]) -> None:
        if len(scores) < self._top + self._bottom:
            return
        ranked = sorted(scores, key=lambda s: (scores[s], s))
        leg = self._gross / 2 if self._bottom else self._gross
        if not self._buffer and self._cap is None:
            weights = {s: leg / self._top for s in ranked[-self._top :]}
            if self._bottom:
                weights |= {s: -leg / self._bottom for s in ranked[: self._bottom]}
            if weights != self._last_weights:
                self._last_weights = weights
                ctx.rebalance(weights)
            return
        previous = self._last_weights or {}
        longs = _slots(
            ranked[::-1], self._top, self._buffer, {s for s, w in previous.items() if w > 0}
        )
        weights = {s: leg / self._top for s in longs}
        if self._bottom:
            shorts = _slots(
                [s for s in ranked if s not in weights],
                self._bottom,
                self._buffer,
                {s for s, w in previous.items() if w < 0},
            )
            weights |= {s: -leg / self._bottom for s in shorts}
        if self._cap is not None:
            weights = _capped(previous, weights, self._cap)
        if weights == previous:
            return
        self._last_weights = weights
        # sells first, so that the cash (and the leverage room) they free is there for the buys
        changes = {
            s: weights.get(s, 0.0) - previous.get(s, 0.0) for s in set(weights) | set(previous)
        }
        for symbol in sorted((s for s, d in changes.items() if d), key=lambda s: (changes[s], s)):
            ctx.order_target_percent(symbol, weights.get(symbol, 0.0))

    def _locked(self, ctx: Context, symbol: str) -> int:
        """``+1`` if the current bar is locked up, ``-1`` locked down, else 0 (price band lock)."""
        bars = [ctx.history(symbol, 2, f) for f in ("open", "high", "low", "close")]
        if len(bars[3]) < 2:
            return 0
        o, h, low, c = (b[-1] for b in bars)
        if not (o == h == low == c):
            return 0
        return 1 if c > bars[3][0] else -1 if c < bars[3][0] else 0

    def _topk_orders(self, ctx: Context, scores: Mapping[str, float]) -> None:
        worst = (-math.inf, "")

        def rank_key(s: str) -> tuple[float, str]:
            return (scores[s], s) if s in scores else worst

        held = sorted(self._book, key=rank_key, reverse=True)
        candidates = [
            s
            for s in sorted(scores, key=rank_key, reverse=True)
            if s not in self._book and ctx.price(s) is not None
        ]
        if self._probability:
            candidates = [s for s in candidates if scores[s] > 0.5]
        if self._only_tradable:
            candidates = [s for s in candidates if self._locked(ctx, s) <= 0]
        n_new = max(self._n_drop + self._top - len(held), 0)
        if self._method_buy == "random":
            today = self._rng.sample(candidates, min(n_new, len(candidates)))
        else:
            today = candidates[:n_new]
        comb = sorted([*held, *today], key=rank_key, reverse=True)
        bottom = set(comb[max(len(comb) - self._n_drop, 0) :]) if self._n_drop else set()
        doomed = [s for s in held if s in bottom]
        if self._method_sell == "random" and self._n_drop:
            doomed = self._rng.sample(held, min(self._n_drop, len(held)))
        sells = []
        for s in doomed:
            filled = self._book[s]
            if filled is None or self._clock - filled < self._hold:
                continue
            if self._only_tradable and self._locked(ctx, s) < 0:
                continue
            sells.append(s)
        for s in sells:
            del self._book[s]
            ctx.order_target_percent(s, 0.0)
        for s in today[: len(sells) + self._top - len(held)]:
            size = self._bet(scores[s]) if self._probability else 1.0
            target = self._discrete(size) if self._probability else size
            if target <= 0:
                continue
            self._book[s] = None
            ctx.order_target_percent(s, target * self._gross / self._top)


def register_ml_signal() -> None:
    """Make ``ml_signal`` resolvable by name (lab configs, ``build_strategy``).  Idempotent."""
    from vietquant.plugins import register_strategy, strategies

    if "ml_signal" not in strategies:
        register_strategy("ml_signal", MLSignalStrategy)
