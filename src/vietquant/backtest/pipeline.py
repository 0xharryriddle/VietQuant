"""``pipeline``: a bt-style algo stack as a backtest strategy.

Each bar the strategy runs a stack of small callables on one shared :class:`State`:
**schedule -> select -> weigh -> transform -> rebalance**.  A step returns ``False`` to stop the
stack for this bar (nothing is traded); the steps that run on a rebalance bar are committed only
if the whole stack succeeded, so a schedule that fires while there is too little history simply
stays due until the weights can be computed (the same rule as ``inverse_volatility`` and the other
periodic built-ins).

Config (all JSON)::

    {"schedule": {"every": "M"},                       # or {"every": 21}, {"on": [...]}, ...
     "select":   {"top": 20, "by": "momentum"},
     "weigh":    "risk_parity",
     "limits":   {"cap": 0.1, "delta": 0.05},
     "gross": 0.95, "lookback": 126, "covariance": "ledoit_wolf"}

* ``schedule``: ``every`` is an int (every N bars) or a calendar rule understood by
  :func:`vietquant.core.schedule.date_rule_from` (``"M"``, ``"month_end"``, ``"W"`` with ``anchor``
  ``"last"`` / ``"first"`` and ``offset``); alternatively ``on`` (dates), ``weekdays``,
  ``day_of_month``.  ``time`` (``{"at": "14:00"}``, ``{"after_open": 30}``,
  ``{"before_close": 15}``, ``{"every": 30}`` in minutes) adds an intraday time.  ``calendar`` is a
  market id (``"vn.hose"``), ``"weekdays"`` (default) or ``"always"``.  ``drift`` ``{"threshold":
  0.05, "metric": "max_abs" | "l1"}`` rebalances when the held weights drift from the last target;
  with ``every`` / ``on`` it combines by ``combine`` (``"or"`` default, ``"and"``).  ``first``
  (default true) makes the first computable bar a rebalance bar.
* ``select``: ``top`` names by ``by`` (``momentum``, ``reversal``, ``low_volatility``,
  ``high_volatility``) over ``lookback`` bars skipping the last ``skip``; omitted = every symbol
  of the universe (``symbols`` restricts it).
* ``weigh``: ``equal``, ``inverse_volatility`` (log returns over ``lookback``, as the built-in),
  or any name of the ``optimizers`` slot (:data:`~vietquant.portfolio.optimize.OPTIMIZERS`, the
  scenario optimisers, plug-ins), ``herc``, ``nco``, ``schur``; a dict
  ``{"method": ..., "lookback": ..., "covariance": ..., "mu": "mean" | "ew_mean" |
  "james_stein", "options": {...}}`` sets the details (``covariance`` any of
  :data:`~vietquant.portfolio.estimators.COVARIANCE_METHODS_EXT`).
* ``limits`` (applied in this order): ``gross`` scale (also a top-level key), ``target_vol`` with
  ``vol_lookback`` / ``max_leverage`` (default 1), ``cap`` per-name limit, ``partial`` (trade only
  that fraction of the way from the held weights to the target: a number in ``(0, 1]``, or
  ``{"risk_aversion": γ, "cost": λ, "rho": ρ}`` for the Gârleanu-Pedersen trading rate of
  :func:`~vietquant.portfolio.dynamic.gp_trade_rate`, per rebalance period), ``delta`` per-name
  and ``turnover`` total change limits versus the held weights, ``over`` glide over N bars.

:func:`pipeline_to_weights` runs the same stack over price arrays and returns the ``NaN``-row
weight matrix of :func:`vietquant.fast.backtest` (a row without ``NaN`` is a rebalance bar).  Its
drift tracking assumes fills at the decision bar's close and no costs.

Not modelled: the stack decides from closes only; there is no volume or fundamentals step.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import time
from typing import Any, Protocol

from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.schedule import (
    Schedule,
    TimeRule,
    after_open,
    at,
    before_close,
    date_rule_from,
    every,
    every_day,
    resolve_calendar,
)
from vietquant.portfolio.covariance import mean_returns
from vietquant.portfolio.dynamic import gp_trade_rate, partial_adjust
from vietquant.portfolio.estimators import (
    covariance_estimators,
    estimate_covariance_ext,
    ew_mean,
    james_stein_mean,
)
from vietquant.portfolio.hierarchical import herc, nco, schur_complementary
from vietquant.portfolio.optimize import OPTIMIZERS, Constraints, optimize, optimizers
from vietquant.portfolio.schedule import (
    DriftTrigger,
    RebalanceOver,
    drifted_weights,
    limit_deltas,
    limit_weights,
    scale_to_vol,
)

__all__ = [
    "PipelineStrategy",
    "State",
    "pipeline_to_weights",
    "run_stack",
]

WEIGHERS = ("equal", "inverse_volatility", *OPTIMIZERS, "herc", "nco", "schur")
_FIXED_WEIGHERS = ("equal", "inverse_volatility", "herc", "nco", "schur")
_SELECT_BY = ("momentum", "reversal", "low_volatility", "high_volatility")


class DataView(Protocol):
    """What the steps read: symbols, the clock and closes up to now (no future data)."""

    symbols: tuple[str, ...]
    now_ns: int

    def closes(self, symbol: str, n: int) -> list[float]: ...

    def current_weights(self) -> dict[str, float]: ...


class State:
    """Shared mutable state of one bar's run through the stack.

    ``selected`` / ``weights`` are the step outputs, ``perm`` persists across bars (counters, the
    last target, a glide in progress) and ``temp`` is cleared every bar.
    """

    __slots__ = ("data", "now_ns", "perm", "prev_ns", "selected", "temp", "weights")

    def __init__(self, data: DataView, perm: dict[str, Any]) -> None:
        self.data = data
        self.now_ns = data.now_ns
        self.prev_ns: int | None = perm.get("prev_ns")
        self.selected: list[str] = []
        self.weights: dict[str, float] = {}
        self.perm = perm
        self.temp: dict[str, Any] = {}


Step = Callable[[State], bool]


def run_stack(steps: Sequence[Step], state: State) -> bool:
    """Run ``steps`` in order until one returns ``False``; on full success call ``commit`` on
    every step that has one.  Returns whether the stack completed."""
    for step in steps:
        if not step(state):
            return False
    for step in steps:
        commit = getattr(step, "commit", None)
        if commit is not None:
            commit(state)
    return True


# ----------------------------------------------------------------------------------------
# Schedule steps
# ----------------------------------------------------------------------------------------


class RunEveryBars:
    """Due every ``n`` bars, first as soon as the rest of the stack can run."""

    def __init__(self, n: int) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("schedule.every must be a positive integer (bars) or a date rule")
        self.n = n

    def __call__(self, state: State) -> bool:
        since = state.perm.get("since")
        if since is not None:
            since += 1
            state.perm["since"] = since
            if since < self.n:
                return False
        return True

    def commit(self, state: State) -> None:
        state.perm["since"] = 0


class RunOnSchedule:
    """Due from the bar on which a calendar event falls until a rebalance succeeds."""

    def __init__(self, schedule: Schedule, first: bool = True) -> None:
        self.schedule, self.first = schedule, first

    def __call__(self, state: State) -> bool:
        key = f"pending_{id(self)}"
        if key not in state.perm:
            state.perm[key] = self.first
        if self.schedule.fires(state.prev_ns, state.now_ns):
            state.perm[key] = True
        return bool(state.perm[key])

    def commit(self, state: State) -> None:
        state.perm[f"pending_{id(self)}"] = False


class RunOnDrift:
    """Due when the held weights drift past the trigger from the last target (and on the first
    bar, when there is no target yet)."""

    def __init__(self, trigger: DriftTrigger) -> None:
        self.trigger = trigger

    def __call__(self, state: State) -> bool:
        target = state.perm.get("target")
        if target is None:
            return True
        return self.trigger(state.data.current_weights(), target)


class RunCombined:
    """``or`` / ``and`` of schedule steps (all evaluated, so counters keep advancing)."""

    def __init__(self, parts: Sequence[Step], op: str) -> None:
        if op not in ("or", "and"):
            raise ValueError("schedule.combine must be 'or' or 'and'")
        self.parts, self.op = list(parts), op

    def __call__(self, state: State) -> bool:
        flags = [p(state) for p in self.parts]
        return any(flags) if self.op == "or" else all(flags)

    def commit(self, state: State) -> None:
        for p in self.parts:
            c = getattr(p, "commit", None)
            if c is not None:
                c(state)


def _time_rule(spec: Mapping[str, object]) -> TimeRule:
    if len(spec) != 1:
        raise ValueError("schedule.time takes exactly one of at, after_open, before_close, every")
    ((key, value),) = spec.items()
    if key == "at":
        return at(value if isinstance(value, time | str) else str(value))  # type: ignore[arg-type]
    makers = {"after_open": after_open, "before_close": before_close, "every": every}
    if key not in makers:
        raise ValueError("schedule.time takes at, after_open, before_close or every")
    return makers[key](value)  # type: ignore[arg-type]


_SCHEDULE_KEYS = {"every", "anchor", "offset", "on", "weekdays", "day_of_month", "carry",
                  "time", "calendar", "drift", "combine", "first"}  # fmt: skip


def build_schedule(spec: Mapping[str, object] | None, calendar: object = None) -> Step:
    """The schedule step of a config (see the module docstring)."""
    spec = {"every": 21} if spec is None else dict(spec)
    unknown = sorted(set(spec) - _SCHEDULE_KEYS)
    if unknown:
        raise ValueError(f"unknown schedule keys: {', '.join(unknown)}")
    first = spec.get("first", True)
    if not isinstance(first, bool):
        raise ValueError("schedule.first must be a boolean")
    parts: list[Step] = []
    cal = spec.get("calendar", calendar)
    calendar_rule = {
        k: v
        for k, v in spec.items()
        if k in ("every", "anchor", "offset", "on", "weekdays", "day_of_month", "carry")
    }
    every_value = spec.get("every")
    if isinstance(every_value, int) and not isinstance(every_value, bool):
        if set(calendar_rule) - {"every"} or "time" in spec:
            raise ValueError("an integer schedule.every (bars) takes no other date or time key")
        parts.append(RunEveryBars(every_value))
    elif calendar_rule:
        rule = date_rule_from(calendar_rule)
        time_rule = _time_rule(spec["time"]) if "time" in spec else None  # type: ignore[arg-type]
        parts.append(RunOnSchedule(Schedule(rule, time_rule, resolve_calendar(cal)), first))
    elif "time" in spec:
        parts.append(
            RunOnSchedule(
                Schedule(every_day(), _time_rule(spec["time"]), resolve_calendar(cal)), first
            )  # type: ignore[arg-type]
        )
    if "drift" in spec:
        d = spec["drift"]
        if not isinstance(d, Mapping) or "threshold" not in d:
            raise ValueError("schedule.drift needs a threshold")
        parts.append(
            RunOnDrift(DriftTrigger(float(d["threshold"]), str(d.get("metric", "max_abs"))))
        )
    if not parts:
        raise ValueError("schedule needs every, on, weekdays, day_of_month, time or drift")
    return parts[0] if len(parts) == 1 else RunCombined(parts, str(spec.get("combine", "or")))


# ----------------------------------------------------------------------------------------
# Select and weigh steps
# ----------------------------------------------------------------------------------------


class SelectUniverse:
    """Select the whole universe (optionally a fixed subset)."""

    def __init__(self, symbols: Sequence[str] | None = None) -> None:
        self.symbols = None if symbols is None else tuple(symbols)

    def __call__(self, state: State) -> bool:
        chosen = self.symbols if self.symbols is not None else state.data.symbols
        unknown = sorted(set(chosen) - set(state.data.symbols))
        if unknown:
            raise ValueError(f"unknown symbols: {', '.join(unknown)}")
        state.selected = list(chosen)
        return bool(state.selected)


class SelectTop:
    """Keep the ``top`` symbols by score (ties by symbol name); symbols without enough history
    are dropped.  ``momentum``: ``close[t-skip] / close[t-lookback] - 1`` (high is good);
    ``reversal``: its negative; ``low_volatility`` / ``high_volatility``: standard deviation of
    simple returns over ``lookback`` (low / high is good)."""

    def __init__(
        self, top: int, by: str, lookback: int, skip: int, symbols: Sequence[str] | None
    ) -> None:
        if isinstance(top, bool) or not isinstance(top, int) or top < 1:
            raise ValueError("select.top must be a positive integer")
        if by not in _SELECT_BY:
            raise ValueError(f"select.by must be one of {_SELECT_BY}")
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 2:
            raise ValueError("select.lookback must be an integer >= 2")
        if isinstance(skip, bool) or not isinstance(skip, int) or not 0 <= skip < lookback:
            raise ValueError("select.skip must satisfy 0 <= skip < lookback")
        self.top, self.by, self.lookback, self.skip = top, by, lookback, skip
        self.base = SelectUniverse(symbols)

    def __call__(self, state: State) -> bool:
        self.base(state)
        scores: dict[str, float] = {}
        need = self.lookback + 1
        for s in state.selected:
            closes = state.data.closes(s, need)
            if len(closes) < need:
                continue
            if self.by in ("momentum", "reversal"):
                recent = closes[len(closes) - 1 - self.skip]
                score = recent / closes[0] - 1.0
                scores[s] = score if self.by == "momentum" else -score
            else:
                rets = [b / a - 1.0 for a, b in zip(closes, closes[1:], strict=False)]
                mean = math.fsum(rets) / len(rets)
                std = math.sqrt(math.fsum((r - mean) ** 2 for r in rets) / (len(rets) - 1))
                scores[s] = -std if self.by == "low_volatility" else std
        ranked = sorted(scores, key=lambda s: (-scores[s], s))
        state.selected = sorted(ranked[: self.top])
        return bool(state.selected)


class WeighEqual:
    def __call__(self, state: State) -> bool:
        if not state.selected:
            return False
        state.weights = {s: 1.0 / len(state.selected) for s in state.selected}
        return True


class WeighInverseVolatility:
    """Weights ``∝ 1 / σ_i`` of log returns over ``window`` (identical arithmetic to the
    ``inverse_volatility`` strategy); symbols without ``window + 1`` closes or constant ones
    drop."""

    def __init__(self, window: int) -> None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 2:
            raise ValueError("lookback must be an integer >= 2")
        self.window = window

    def __call__(self, state: State) -> bool:
        inverse = {}
        for s in state.selected:
            closes = state.data.closes(s, self.window + 1)
            if len(closes) < self.window + 1:
                continue
            logs = [math.log(c) for c in closes]
            rets = [b - a for a, b in zip(logs, logs[1:], strict=False)]
            mean = math.fsum(rets) / len(rets)
            var = math.fsum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
            if var > 0:
                inverse[s] = 1.0 / math.sqrt(var)
        if not inverse:
            return False
        state.weights = inverse  # relative weights; the Scale step normalises them once
        return True


class WeighOptimizer:
    """Estimate returns / covariance over ``lookback`` simple returns and run an optimiser
    (long-only, fully invested; scaled to ``gross`` by the transform stage)."""

    def __init__(
        self, method: str, lookback: int, covariance: str, mu: str, options: Mapping[str, Any],
        cov_options: Mapping[str, Any],
    ) -> None:  # fmt: skip
        if covariance not in covariance_estimators:
            if isinstance(covariance, str):
                covariance_estimators.require_enabled(covariance)
            raise ValueError(f"covariance must be one of {covariance_estimators.names()}")
        if mu not in ("mean", "ew_mean", "james_stein"):
            raise ValueError("weigh.mu must be 'mean', 'ew_mean' or 'james_stein'")
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 3:
            raise ValueError("lookback must be an integer >= 3")
        self.method, self.lookback, self.covariance, self.mu = method, lookback, covariance, mu
        self.options, self.cov_options = dict(options), dict(cov_options)

    def __call__(self, state: State) -> bool:
        need = self.lookback + 1
        columns: dict[str, list[float]] = {}
        for s in state.selected:
            closes = state.data.closes(s, need)
            if len(closes) < need:
                continue
            rets = [b / a - 1.0 for a, b in zip(closes, closes[1:], strict=False)]
            if max(rets) > min(rets):
                columns[s] = rets
        names = sorted(columns)
        if len(names) < 2:
            return False
        rows = [[columns[s][t] for s in names] for t in range(self.lookback)]
        cov = estimate_covariance_ext(rows, self.covariance, **self.cov_options)
        mu = None
        if self.method in ("mean_variance", "max_sharpe", "nco") or self.method not in WEIGHERS:
            if self.mu == "mean":
                mu = mean_returns(rows)
            elif self.mu == "ew_mean":
                mu = ew_mean(rows, halflife=self.lookback / 4)
            else:
                mu = james_stein_mean(rows)
        if self.method == "herc":
            alloc = herc(rows, cov=cov, names=names, **self.options)
        elif self.method == "nco":
            alloc = nco(rows, cov=cov, mu=mu, names=names, **self.options)
        elif self.method == "schur":
            alloc = schur_complementary(cov, names=names, **self.options)
        else:
            alloc = optimize(
                self.method, cov, mu=mu, constraints=Constraints(long_only=True), names=names,
                returns=rows, **self.options,
            )  # fmt: skip
        state.weights = alloc.as_dict()
        return True


def build_weigh(spec: object, lookback: int) -> Step:
    cfg: dict[str, Any] = {"method": spec} if isinstance(spec, str) else dict(spec)  # type: ignore[arg-type]
    method = cfg.pop("method", None)
    if method not in _FIXED_WEIGHERS and method not in optimizers:
        if isinstance(method, str):
            optimizers.require_enabled(method)
        raise ValueError(f"weigh.method must be one of {[*_FIXED_WEIGHERS, *optimizers.names()]}")
    look = cfg.pop("lookback", lookback)
    options = cfg.pop("options", {})
    covariance = cfg.pop("covariance", "sample")
    cov_options = cfg.pop("covariance_options", {})
    mu = cfg.pop("mu", "mean")
    if cfg:
        raise ValueError(f"unknown weigh keys: {', '.join(sorted(cfg))}")
    if method == "equal":
        return WeighEqual()
    if method == "inverse_volatility":
        return WeighInverseVolatility(look)
    return WeighOptimizer(method, look, covariance, mu, options, cov_options)


# ----------------------------------------------------------------------------------------
# Transform steps
# ----------------------------------------------------------------------------------------


class Scale:
    """Scale the weights to ``Σ w = gross``."""

    def __init__(self, gross: float) -> None:
        if not (isinstance(gross, int | float) and math.isfinite(gross) and gross > 0):
            raise ValueError("gross must be positive and finite")
        self.gross = float(gross)

    def __call__(self, state: State) -> bool:
        total = sum(state.weights.values())
        if total <= 0:
            return False
        state.weights = {s: self.gross * w / total for s, w in state.weights.items()}
        return True


class TargetVol:
    """Scale to an annualised volatility ``target`` measured over ``lookback`` simple returns,
    leaving ``Σ|w| <= max_leverage``."""

    def __init__(
        self, target: float, lookback: int, max_leverage: float, periods_per_year: int
    ) -> None:
        self.target, self.lookback = target, lookback
        self.max_leverage, self.ppy = max_leverage, periods_per_year
        if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 3:
            raise ValueError("limits.vol_lookback must be an integer >= 3")

    def __call__(self, state: State) -> bool:
        names = sorted(state.weights)
        need = self.lookback + 1
        cols = []
        for s in names:
            closes = state.data.closes(s, need)
            if len(closes) < need:
                return False
            cols.append([b / a - 1.0 for a, b in zip(closes, closes[1:], strict=False)])
        rows = [[c[t] for c in cols] for t in range(self.lookback)]
        try:
            scaled, _ = scale_to_vol(
                state.weights, rows, self.target, names=names, periods_per_year=self.ppy,
                max_leverage=self.max_leverage,
            )  # fmt: skip
        except ValueError:
            return False
        state.weights = scaled
        return True


class Cap:
    def __init__(self, cap: float) -> None:
        self.cap = cap

    def __call__(self, state: State) -> bool:
        state.weights = limit_weights(state.weights, self.cap)
        return True


class PartialAdjust:
    """Trade ``rate`` of the way from the held weights to the target (partial adjustment)."""

    def __init__(self, rate: float) -> None:
        self.rate = rate

    def __call__(self, state: State) -> bool:
        state.weights = partial_adjust(state.data.current_weights(), state.weights, self.rate)
        return True


def _partial_rate(spec: object) -> float:
    keys = {"risk_aversion", "cost", "rho"}
    if isinstance(spec, Mapping):
        if set(spec) != keys:
            raise ValueError("limits.partial as a mapping needs exactly risk_aversion, cost, rho")
        return gp_trade_rate(spec["risk_aversion"], spec["cost"], spec["rho"])
    if isinstance(spec, bool) or not isinstance(spec, int | float) or not 0 < spec <= 1:
        raise ValueError("limits.partial must be a number in (0, 1] or a gp_trade_rate mapping")
    return float(spec)


class LimitChange:
    """Limit the move from the held weights (``delta`` per name, ``turnover`` in total)."""

    def __init__(self, delta: float | None, turnover: float | None) -> None:
        self.delta, self.turnover = delta, turnover

    def __call__(self, state: State) -> bool:
        state.weights = limit_deltas(
            state.weights, state.data.current_weights(), self.delta, max_turnover=self.turnover
        )
        return True


class Glide:
    """Spread the move over ``n`` bars: this bar trades the first slice, later bars the rest."""

    def __init__(self, n: int) -> None:
        self.glide = RebalanceOver(n)

    def __call__(self, state: State) -> bool:
        state.perm["glide"] = self.glide
        self.glide.start(state.data.current_weights(), state.weights)
        first = self.glide.next()
        assert first is not None
        state.temp["final_target"] = dict(state.weights)
        state.weights = first
        return True


_LIMIT_KEYS = {"cap", "partial", "delta", "turnover", "target_vol", "vol_lookback", "max_leverage",
               "periods_per_year", "over", "gross"}  # fmt: skip


def build_transforms(limits: Mapping[str, Any] | None, gross: float, lookback: int) -> list[Step]:
    cfg = dict(limits or {})
    unknown = sorted(set(cfg) - _LIMIT_KEYS)
    if unknown:
        raise ValueError(f"unknown limits keys: {', '.join(unknown)}")
    steps: list[Step] = [Scale(cfg.get("gross", gross))]
    if cfg.get("target_vol") is not None:
        steps.append(
            TargetVol(
                float(cfg["target_vol"]),
                cfg.get("vol_lookback", lookback),
                float(cfg.get("max_leverage", 1.0)),
                cfg.get("periods_per_year", 252),
            )  # fmt: skip
        )
    elif "vol_lookback" in cfg or "max_leverage" in cfg:
        raise ValueError("vol_lookback and max_leverage need limits.target_vol")
    if cfg.get("cap") is not None:
        cap = cfg["cap"]
        if not (isinstance(cap, int | float) and math.isfinite(cap) and cap > 0):
            raise ValueError("limits.cap must be positive and finite")
        steps.append(Cap(float(cap)))
    if cfg.get("partial") is not None:
        steps.append(PartialAdjust(_partial_rate(cfg["partial"])))
    if cfg.get("delta") is not None or cfg.get("turnover") is not None:
        for key in ("delta", "turnover"):
            v = cfg.get(key)
            if v is not None and not (isinstance(v, int | float) and math.isfinite(v) and v > 0):
                raise ValueError(f"limits.{key} must be positive and finite")
        steps.append(LimitChange(cfg.get("delta"), cfg.get("turnover")))
    if cfg.get("over") is not None:
        steps.append(Glide(cfg["over"]))
    return steps


# ----------------------------------------------------------------------------------------
# The stack
# ----------------------------------------------------------------------------------------


class Rebalance:
    """Last step: hand the weights to the engine and remember the target."""

    def __init__(self, sink: Callable[[dict[str, float]], None]) -> None:
        self.sink = sink

    def __call__(self, state: State) -> bool:
        self.sink(state.weights)
        return True

    def commit(self, state: State) -> None:
        state.perm["target"] = state.temp.get("final_target", dict(state.weights))


def _build_stack(config: Mapping[str, Any], sink: Callable[[dict[str, float]], None]) -> list[Step]:
    select = config["select"]
    if select is None:
        pick: Step = SelectUniverse(config["symbols"])
    else:
        keys = {"top", "by", "lookback", "skip"}
        if not isinstance(select, Mapping) or "top" not in select or set(select) - keys:
            raise ValueError("select must be a mapping with top and optionally by, lookback, skip")
        pick = SelectTop(
            select["top"], select.get("by", "momentum"),
            select.get("lookback", config["lookback"]), select.get("skip", 0), config["symbols"],
        )  # fmt: skip
    return [
        build_schedule(config["schedule"], config["calendar"]),
        pick,
        build_weigh(config["weigh"], config["lookback"]),
        *build_transforms(config["limits"], config["gross"], config["lookback"]),
        Rebalance(sink),
    ]


def _check_config(
    schedule: Any, select: Any, weigh: Any, limits: Any, gross: float, lookback: int,
    symbols: Sequence[str] | None,
) -> dict[str, Any]:  # fmt: skip
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 2:
        raise ValueError("lookback must be an integer >= 2")
    if symbols is not None and (isinstance(symbols, str) or not symbols):
        raise ValueError("symbols must be a nonempty list of symbol names")
    for label, value in (("schedule", schedule), ("select", select), ("limits", limits)):
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(f"{label} must be a mapping or omitted")
    return {
        "schedule": copy.deepcopy(schedule), "select": copy.deepcopy(select),
        "weigh": copy.deepcopy(weigh), "limits": copy.deepcopy(limits), "gross": gross,
        "lookback": lookback, "symbols": None if symbols is None else list(symbols),
    }  # fmt: skip


class _CtxData:
    """:class:`DataView` over a backtest :class:`Context`."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self.symbols = ctx.symbols
        self.now_ns = ctx.ts_ns

    def closes(self, symbol: str, n: int) -> list[float]:
        return [float(c) for c in self.ctx.history(symbol, n)]

    def current_weights(self) -> dict[str, float]:
        pf = self.ctx.portfolio
        equity = pf.equity
        if equity <= 0:
            return {}
        return {p.symbol: float(pf.market_value(p.symbol) / equity) for p in pf.positions}


class PipelineStrategy(Strategy):
    """The algo stack as a :class:`Strategy` (see the module docstring for the config)."""

    name = "pipeline"

    def __init__(
        self,
        schedule: Mapping[str, Any] | None = None,
        select: Mapping[str, Any] | None = None,
        weigh: str | Mapping[str, Any] = "equal",
        limits: Mapping[str, Any] | None = None,
        gross: float = 0.95,
        lookback: int = 60,
        calendar: str | None = None,
        symbols: Sequence[str] | None = None,
    ) -> None:
        config = _check_config(schedule, select, weigh, limits, gross, lookback, symbols)
        config["calendar"] = calendar
        super().__init__(**copy.deepcopy(config))
        self._config = config
        self._perm: dict[str, Any] = {}
        self._steps: list[Step] = []
        self._pending: dict[str, float] | None = None
        _build_stack(config, lambda w: None)  # validate eagerly

    def on_start(self, ctx: Context) -> None:
        self._perm = {}
        self._pending = None
        self._steps = _build_stack(self._config, self._send)

    def _send(self, weights: dict[str, float]) -> None:
        self._pending = dict(weights)

    def on_bar(self, ctx: Context) -> None:
        self._pending = None
        state = State(_CtxData(ctx), self._perm)
        glide = self._perm.get("glide")
        if glide is not None and glide.active:
            step = glide.next()
            _tick_since(self._perm)
            if step is not None:
                self._pending = dict(step)
                ctx.rebalance(step)
        elif run_stack(self._steps, state) and self._pending is not None:
            ctx.rebalance(self._pending)
        self._perm["prev_ns"] = ctx.ts_ns


# ----------------------------------------------------------------------------------------
# Array runner for the fast engine
# ----------------------------------------------------------------------------------------


class _PanelData:
    """:class:`DataView` over float arrays; weights drift with the closes between rebalances."""

    def __init__(self, symbols: tuple[str, ...], closes: Any, ts_ns: Sequence[int]) -> None:
        self.symbols = symbols
        self._closes = closes
        self._ts = ts_ns
        self.t = 0
        self.now_ns = int(ts_ns[0])
        self.held: dict[str, float] = {}

    def at(self, t: int) -> None:
        self.t, self.now_ns = t, int(self._ts[t])

    def closes(self, symbol: str, n: int) -> list[float]:
        j = self.symbols.index(symbol)
        lo = max(0, self.t + 1 - n)
        return [float(v) for v in self._closes[lo : self.t + 1, j]]

    def current_weights(self) -> dict[str, float]:
        return dict(self.held)

    def drift_step(self) -> None:
        if self.t == 0 or not self.held:
            return
        rets = {
            s: float(self._closes[self.t, j] / self._closes[self.t - 1, j] - 1.0)
            for j, s in enumerate(self.symbols)
            if s in self.held
        }
        self.held = drifted_weights(self.held, rets)


def _tick_since(perm: dict[str, Any]) -> None:
    """Advance the bar counter of an ``every: N`` schedule during a glide (it is not run then)."""
    since = perm.get("since")
    if since is not None:
        perm["since"] = since + 1


def pipeline_to_weights(
    closes: Any,
    ts_ns: Sequence[int],
    symbols: Sequence[str],
    *,
    schedule: Mapping[str, Any] | None = None,
    select: Mapping[str, Any] | None = None,
    weigh: str | Mapping[str, Any] = "equal",
    limits: Mapping[str, Any] | None = None,
    gross: float = 0.95,
    lookback: int = 60,
    calendar: str | None = None,
    universe: Sequence[str] | None = None,
) -> Any:
    """Run the stack over a ``(T, N)`` close array and return the ``(T, N)`` weight matrix for
    :func:`vietquant.fast.backtest`: ``NaN`` rows mean "no order", a row of numbers is a
    rebalance (symbols not selected get 0).  Needs numpy (the ``fast`` extra)."""
    from vietquant.fast._np import np

    arr = np.asarray(closes, dtype=np.float64)
    names = tuple(symbols)
    if arr.ndim != 2 or arr.shape != (len(ts_ns), len(names)):
        raise ValueError("closes must have shape (len(ts_ns), len(symbols))")
    config = _check_config(schedule, select, weigh, limits, gross, lookback, universe)
    config["calendar"] = calendar
    out = np.full(arr.shape, np.nan)
    data = _PanelData(names, arr, ts_ns)
    row: dict[str, float] | None = None

    def sink(weights: dict[str, float]) -> None:
        nonlocal row
        row = dict(weights)

    steps = _build_stack(config, sink)
    perm: dict[str, Any] = {}
    for t in range(len(ts_ns)):
        data.at(t)
        data.drift_step()
        row = None
        glide = perm.get("glide")
        if glide is not None and glide.active:
            row = glide.next()
            _tick_since(perm)
        else:
            run_stack(steps, State(data, perm))
        if row is not None:
            out[t] = 0.0
            for s, w in row.items():
                out[t, names.index(s)] = w
            data.held = {s: w for s, w in row.items() if w != 0.0}
        perm["prev_ns"] = int(ts_ns[t])
    return out
