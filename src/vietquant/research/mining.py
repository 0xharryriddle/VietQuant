"""Budgeted factor mining: every candidate expression is a counted trial of a :class:`Study`.

``mine(study, data, proposer, rounds=...)`` repeatedly asks a *proposer* for expression strings,
scores each on the research window and records it in the study with its per-bar long-short
return series, so the study's Deflated Sharpe Ratio deflates the best candidate by the **true**
number of expressions tried.  Nothing is hidden: invalid or duplicate proposals are counted in
the result, valid ones are all trials.

Scoring (research proxy, not a backtest).  At every bar the cross-section of factor values is
ranked; ``rank_ic`` is the mean Spearman correlation with the next-``horizon`` simple return
(``close[t+h] / close[t] - 1`` of each symbol's own bars).  The trial's return series is the
dollar-neutral rank-weighted portfolio ``sum_i w_i r_i`` with ``w_i`` the centred average ranks
(gross exposure 1) and ``r_i`` the next-bar return, stamped at the decision bar; it assumes
trading at the close it is formed on, with no costs.  Bars with fewer than ``min_names`` names
contribute ``0``.  Orientation is **not** flipped: ``Neg(x)`` is a different candidate (the
mutator proposes such wraps), because choosing the sign after looking would be an unrecorded
degree of freedom.

Holdout.  ``holdout=0.2`` reserves the last 20 % of the bars (a datetime / ns cutoff also works);
proposals are scored and recorded on the earlier bars only (labels are truncated at the cutoff,
so none looks into the holdout).  The leaderboard then reports each top candidate's holdout IC
once, after ranking; that reading is not a lockbox.  A sealed study's lockbox
(:meth:`Study.seal`) is always excluded through :meth:`Study.research_view`.

Proposers.  :class:`GrammarRandom` draws random expression trees (with common alpha motifs);
:class:`Mutator` perturbs the best candidates seen (window, field, operator, subtree, wrap,
crossover).  Both take an explicit ``seed`` and are deterministic.  Any object with
``propose(history) -> list[str]`` is a proposer (for example an LLM behind your own wrapper).
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from vietquant import analytics
from vietquant.core.domain import from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.features import expr_kernels as K
from vietquant.features.expr import (
    EvalContext,
    ExprError,
    Node,
    build_node,
    compile_expr,
    field_node,
)
from vietquant.research.study import SIGNIFICANCE, Study, StudyReport
from vietquant.tables import Table

__all__ = [
    "Candidate",
    "GrammarRandom",
    "MiningResult",
    "Mutator",
    "Proposer",
    "make_proposer",
    "mine",
]

METRICS = ("rank_ic", "ic_ir", "sharpe")
_MIN_TRAIN_BARS = 30
_DEFAULT_FIELDS = ("close", "open", "high", "low", "volume")
_DEFAULT_WINDOWS = (2, 3, 5, 10, 20, 40, 60)


# ======================================================================= proposers
@dataclass(frozen=True, slots=True)
class Candidate:
    """One scored expression: what a proposer sees in ``history``."""

    expr: str
    hash: str
    score: float | None
    ic_mean: float | None
    ic_ir: float | None
    sharpe: float | None
    n_obs: int
    trial_seq: int


class Proposer(Protocol):
    """``propose(history)`` returns expression strings (invalid ones are counted and skipped)."""

    def propose(self, history: Sequence[Candidate]) -> list[str]: ...


_TS_UNARY = ("Mean", "Std", "Max", "Min", "Sum", "Med", "EMA", "WMA", "Slope", "Resi", "Rank")
_TS_UNARY_EXTRA = ("IdxMax", "IdxMin", "Delta", "Ref", "Skew", "Mad")
_BINARY = ("Add", "Sub", "Mul", "Div", "Greater", "Less")
_UNARY = ("Abs", "Neg", "Sign")
_CS = ("CSRank", "CSZScore")
_SWAP_GROUPS: tuple[tuple[str, ...], ...] = (
    ("Mean", "Med", "EMA", "WMA", "Max", "Min"),
    ("Std", "Mad", "Slope", "Resi"),
    ("Sum", "Mean"),
    ("Add", "Sub", "Mul", "Div"),
    ("Greater", "Less"),
    ("Abs", "Neg", "Sign"),
    ("Corr", "Cov"),
    ("CSRank", "CSZScore"),
    ("IdxMax", "IdxMin"),
)


class GrammarRandom:
    """Random expression trees of at most ``depth`` nested operators.

    ``fields`` are the ``$`` fields drawn from (``$vwap`` is excluded unless you add it and
    supply ``vwap=`` to :func:`mine`); ``windows`` the window sizes; ``motif_rate`` the share of
    structured motifs (ratio of two means, momentum, z-score, rolling correlation) among
    sub-trees; ``batch`` how many expressions each round proposes.
    """

    def __init__(
        self,
        seed: int,
        *,
        depth: int = 3,
        fields: Sequence[str] = _DEFAULT_FIELDS,
        windows: Sequence[int] = _DEFAULT_WINDOWS,
        batch: int = 8,
        motif_rate: float = 0.3,
        cross_sectional: bool = True,
    ) -> None:
        if depth < 1 or batch < 1 or not fields or not windows:
            raise ValueError("depth and batch must be >= 1; fields and windows non-empty")
        if not 0.0 <= motif_rate <= 1.0:
            raise ValueError("motif_rate must be in [0, 1]")
        self.rng = random.Random(seed)
        self.depth = depth
        self.fields = tuple(fields)
        self.windows = tuple(windows)
        self.batch = batch
        self.motif_rate = motif_rate
        self.cross_sectional = cross_sectional

    # ---- building blocks
    def _f(self) -> Node:
        return field_node(self.rng.choice(self.fields))

    def _window(self, floor: int = 1) -> int:
        return self.rng.choice([w for w in self.windows if w >= floor] or [floor])

    def _motif(self, depth: int) -> Node:
        r = self.rng
        kind = r.choice(("ratio", "momentum", "zscore", "corr"))
        a = self._sub(depth - 1) if depth > 1 and r.random() < 0.4 else self._f()
        w1 = self._window(2)
        w2 = self._window(2)
        if w1 == w2:
            w2 = max(self.windows)
            w1 = min(self.windows)
        lo, hi = min(w1, w2), max(w1, w2)
        if kind == "ratio":
            return build_node("Div", [build_node("Mean", [a], [lo]), build_node("Mean", [a], [hi])])
        if kind == "momentum":
            return build_node("Div", [a, build_node("Ref", [a], [hi])])
        if kind == "zscore":
            return build_node(
                "Div",
                [
                    build_node("Sub", [a, build_node("Mean", [a], [hi])]),
                    build_node("Std", [a], [hi]),
                ],
            )
        return build_node("Corr", [a, self._f()], [max(hi, 3)])

    def _sub(self, depth: int) -> Node:
        r = self.rng
        if depth <= 0 or r.random() < 0.12:
            return self._f()
        if depth >= 1 and r.random() < self.motif_rate:
            return self._motif(depth)
        roll = r.random()
        if roll < 0.45:
            ops = _TS_UNARY if r.random() < 0.8 else _TS_UNARY_EXTRA
            op = r.choice(ops)
            floor = {"Skew": 3}.get(op, 1 if op in ("Delta", "Ref") else 2)
            return build_node(op, [self._sub(depth - 1)], [self._window(floor)])
        if roll < 0.75:
            return build_node(r.choice(_BINARY), [self._sub(depth - 1), self._sub(depth - 1)])
        if roll < 0.85:
            return build_node(
                r.choice(("Corr", "Cov")),
                [self._sub(depth - 1), self._sub(depth - 1)],
                [self._window(3)],
            )
        if roll < 0.93 or not self.cross_sectional:
            return build_node(r.choice(_UNARY), [self._sub(depth - 1)])
        return build_node(r.choice(_CS), [self._sub(depth - 1)])

    def expression(self, depth: int | None = None) -> Node:
        """One random expression tree."""
        return self._sub(self.depth if depth is None else depth)

    def propose(self, history: Sequence[Candidate]) -> list[str]:
        return [self.expression().key for _ in range(self.batch)]


class Mutator:
    """Perturb the best candidates of the history; falls back to random trees without any.

    ``parents`` is how many top-scoring candidates are mutation parents; each proposal applies
    one of: window change, field swap, operator swap, subtree replacement, wrapping
    (``CSRank`` / ``Neg`` / ``Delta`` / rolling mean), or crossover with another parent.
    """

    def __init__(
        self,
        seed: int,
        *,
        parents: int = 3,
        batch: int = 8,
        generator: GrammarRandom | None = None,
    ) -> None:
        if parents < 1 or batch < 1:
            raise ValueError("parents and batch must be >= 1")
        self.rng = random.Random(seed)
        self.parents = parents
        self.batch = batch
        self.generator = generator or GrammarRandom(seed + 1, depth=2, batch=batch)
        self._seen: set[str] = set()

    def propose(self, history: Sequence[Candidate]) -> list[str]:
        self._seen.update(c.expr for c in history)
        ranked = sorted(
            (c for c in history if c.score is not None and math.isfinite(c.score)),
            key=lambda c: (-(c.score or 0.0), c.hash),
        )[: self.parents]
        out: list[str] = []
        tries = 0
        while len(out) < self.batch and tries < self.batch * 20:
            tries += 1
            if not ranked:
                key = self.generator.expression().key
            else:
                key = self._mutate(ranked)
            if key and key not in self._seen and key not in out:
                out.append(key)
        return out

    # ---- mutation
    def _mutate(self, ranked: Sequence[Candidate]) -> str | None:
        r = self.rng
        parent = compile_expr(r.choice(ranked).expr).root
        nodes = list(parent.walk())
        index = r.randrange(len(nodes))
        target = nodes[index]
        kind = r.choice(("window", "field", "swap", "subtree", "wrap", "cross"))
        try:
            if kind == "window" and target.params and isinstance(target.params[0], int):
                old = target.params[0]
                options = [w for w in self.generator.windows if w != old] or [old + 1]
                new = build_node(target.op, target.args, (r.choice(options), *target.params[1:]))
            elif kind == "field" and target.op == "field":
                options = [f for f in self.generator.fields if f != target.params[0]]
                new = self.generator._f() if not options else field_node(r.choice(options))
            elif kind == "swap":
                group = next((g for g in _SWAP_GROUPS if target.op in g), None)
                if group is None:
                    return None
                new = build_node(
                    r.choice([g for g in group if g != target.op]), target.args, target.params
                )
            elif kind == "wrap":
                wrap = r.choice(("CSRank", "Neg", "Delta", "Mean", "Abs"))
                params = [r.choice(self.generator.windows)] if wrap in ("Delta", "Mean") else []
                new = build_node(wrap, [target], params)
            elif kind == "cross" and len(ranked) > 1:
                other = compile_expr(r.choice(ranked).expr).root
                new = build_node(r.choice(("Add", "Sub", "Mul", "Div")), [target, other])
            else:
                new = self.generator.expression(2)
            return _replace(parent, index, new).key
        except ExprError:
            return None


def _replace(root: Node, index: int, new: Node) -> Node:
    """``root`` with the ``index``-th node (depth-first, pre-order) replaced by ``new``."""
    counter = [0]

    def walk(node: Node) -> Node:
        here = counter[0]
        counter[0] += 1
        if here == index:
            skip(node)  # consume the replaced subtree's slots so later indices stay aligned
            return new
        if not node.args:
            return node
        kids = tuple(walk(a) for a in node.args)
        return build_node(node.op, kids, node.params)

    def skip(node: Node) -> None:
        for a in node.args:
            counter[0] += 1
            skip(a)

    return walk(root)


def make_proposer(spec: str | Mapping[str, Any], *, seed: int) -> Proposer:
    """Build a built-in proposer from ``"grammar_random"`` / ``"mutate"`` or a config mapping
    ``{"name": "grammar_random", "depth": 3, "batch": 8, ...}`` (extra keys are the constructor
    arguments)."""
    config: dict[str, Any] = {"name": spec} if isinstance(spec, str) else dict(spec)
    name = config.pop("name", None)
    if name == "grammar_random":
        return GrammarRandom(seed, **config)
    if name in ("mutate", "mutator"):
        return Mutator(seed, **config)
    raise ValueError(f"unknown proposer {name!r}; use 'grammar_random' or 'mutate'")


# ======================================================================= scoring
class _Scorer:
    """Cross-sectional scoring of factor values on one dataset slice."""

    def __init__(
        self, data: MarketData, horizon: int, min_names: int, start_ns: int | None
    ) -> None:
        self.symbols = data.symbols
        self.ts = [list(data.series(s, "close")[0]) for s in self.symbols]
        closes = [[float(c) for c in data.series(s, "close")[1]] for s in self.symbols]
        self.fwd = {h: [_forward(c, h) for c in closes] for h in {1, horizon}}
        self.min_names = min_names
        grid = sorted({t for stamps in self.ts for t in stamps})
        self.grid = grid[:-1] if len(grid) > 1 else grid  # last bar has no next-bar return
        by_ts: dict[int, list[tuple[int, int]]] = {}
        for s, stamps in enumerate(self.ts):
            for p, t in enumerate(stamps):
                by_ts.setdefault(t, []).append((s, p))
        self.slots_ic: list[tuple[int, list[tuple[int, int]]]] = []
        self.slots_ret: list[tuple[int, list[tuple[int, int]]]] = []
        self.pos = {t: i for i, t in enumerate(self.grid)}
        for t in self.grid:
            if start_ns is not None and t < start_ns:
                continue
            members = by_ts[t]
            ic_members = [(s, p) for s, p in members if math.isfinite(self.fwd[horizon][s][p])]
            ret_members = [(s, p) for s, p in members if math.isfinite(self.fwd[1][s][p])]
            if len(ic_members) >= min_names:
                self.slots_ic.append((self.pos[t], ic_members))
            if len(ret_members) >= min_names:
                self.slots_ret.append((self.pos[t], ret_members))
        self.horizon = horizon

    def score(self, values: list[list[float]]) -> tuple[list[float], list[float]]:
        """``(ic per scored bar, long-short return per grid bar)``."""
        ics: list[float] = []
        fwd_h = self.fwd[self.horizon]
        for _, members in self.slots_ic:
            pairs = [(values[s][p], fwd_h[s][p]) for s, p in members if math.isfinite(values[s][p])]
            if len(pairs) < self.min_names:
                continue
            ic = _spearman([a for a, _ in pairs], [b for _, b in pairs])
            if ic is not None:
                ics.append(ic)
        series = [0.0] * len(self.grid)
        fwd_1 = self.fwd[1]
        for i, members in self.slots_ret:
            pairs = [(values[s][p], fwd_1[s][p]) for s, p in members if math.isfinite(values[s][p])]
            if len(pairs) < self.min_names:
                continue
            ranks = K.average_ranks_of([a for a, _ in pairs])
            mean = math.fsum(ranks) / len(ranks)
            weights = [r - mean for r in ranks]
            gross = math.fsum(abs(w) for w in weights)
            if gross > 0:
                series[i] = (
                    math.fsum(w * b for w, (_, b) in zip(weights, pairs, strict=True)) / gross
                )
        return ics, series


def _forward(close: list[float], h: int) -> list[float]:
    n = len(close)
    return [close[i + h] / close[i] - 1.0 if i + h < n else math.nan for i in range(n)]


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    rx, ry = K.average_ranks_of(xs), K.average_ranks_of(ys)
    n = len(rx)
    mx, my = math.fsum(rx) / n, math.fsum(ry) / n
    sxx = math.fsum((a - mx) ** 2 for a in rx)
    syy = math.fsum((b - my) ** 2 for b in ry)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def _summarise(
    ics: Sequence[float], returns: Sequence[float], metric: str
) -> dict[str, float | None]:
    ic_mean = math.fsum(ics) / len(ics) if ics else None
    ic_ir = None
    if len(ics) > 1:
        sd = statistics.stdev(ics)
        ic_ir = ic_mean / sd if sd > 0 and ic_mean is not None else None
    sharpe = None
    if len(returns) > 1:
        sd = statistics.stdev(returns)
        sharpe = math.fsum(returns) / len(returns) / sd if sd > 0 else 0.0
    score = {"rank_ic": ic_mean, "ic_ir": ic_ir, "sharpe": sharpe}[metric]
    return {"ic_mean": ic_mean, "ic_ir": ic_ir, "sharpe": sharpe, "score": score}


# ======================================================================= mine
@dataclass(frozen=True)
class MiningResult:
    """Outcome of :func:`mine`.

    ``leaderboard`` (best ``top`` candidates by the metric) has columns ``rank, expr, hash,
    score, ic_mean, ic_ir, sharpe, dsr, significant, holdout_ic, trial_seq``; ``dsr`` is the
    Deflated Sharpe probability of that candidate against the study's *total* trial count.
    ``report`` is the study's own verdict.
    """

    leaderboard: Table
    report: StudyReport
    candidates: tuple[Candidate, ...]
    n_recorded: int
    n_invalid: int
    n_duplicates: int
    n_trials: int
    rounds: int
    train_range: tuple[datetime, datetime]
    holdout_range: tuple[datetime, datetime] | None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def best(self) -> Candidate | None:
        scored = [c for c in self.candidates if c.score is not None]
        return max(scored, key=lambda c: (c.score, c.hash), default=None)  # type: ignore[type-var,return-value]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_recorded": self.n_recorded,
            "n_invalid": self.n_invalid,
            "n_duplicates": self.n_duplicates,
            "n_trials": self.n_trials,
            "rounds": self.rounds,
            "train_range": [t.isoformat() for t in self.train_range],
            "holdout_range": None
            if self.holdout_range is None
            else [t.isoformat() for t in self.holdout_range],
            "leaderboard": self.leaderboard.to_dict(),
            "report": self.report.to_dict(),
            "notes": list(self.notes),
        }


def _split(
    view: MarketData, holdout: float | datetime | int | None
) -> tuple[MarketData, int | None]:
    timeline = view.timeline
    if holdout is None:
        return view, None
    if isinstance(holdout, datetime):
        cut = to_ns(holdout)
    elif isinstance(holdout, float) and not isinstance(holdout, bool):
        if not 0.0 < holdout < 1.0:
            raise ValueError("a float holdout must be a fraction in (0, 1)")
        cut = timeline[min(len(timeline) - 1, int(len(timeline) * (1.0 - holdout)))]
    elif isinstance(holdout, int) and not isinstance(holdout, bool):
        cut = holdout
    else:
        raise ValueError("holdout must be a fraction, a datetime, a ts_ns int or None")
    if cut <= timeline[0] or cut > timeline[-1]:
        raise ValueError("the holdout cutoff must fall inside the data")
    return view.between(timeline[0], cut - 1), cut


def mine(
    study: Study,
    data: MarketData,
    proposer: Proposer,
    *,
    rounds: int,
    metric: str = "rank_ic",
    horizon: int = 1,
    holdout: float | datetime | int | None = None,
    min_names: int = 5,
    top: int = 10,
    engine: str = "auto",
    vwap: Mapping[str, Mapping[int, Any]] | str | None = None,
    source: str = "mining",
    periods_per_year: int | None = None,
    data_fingerprint: str | None = None,
) -> MiningResult:
    """Propose, score and record candidates for ``rounds`` rounds; see the module docstring.

    Every valid, new expression becomes one trial of ``study`` (kind ``custom``, source
    ``source``) carrying its long-short return series, so ``study.report()`` deflates by the
    full count.  The trials' ``periods_per_year`` is inferred from the research view's bars
    when ``None`` (:func:`vietquant.analytics.resolve_periods_per_year`; ``data`` does not say
    whether its bars are real, so daily bars on every day of the week get 252 and a
    :class:`UserWarning`: pass 365 for a market that trades every day, 252 for calendar-day
    synthetic bars).  Every trial stores
    ``data_fingerprint``: pass :func:`vietquant.experiments.fingerprint` of
    ``study.research_view(data)`` when it is at hand (it is not computed here, where hashing
    the bars costs about half a candidate's scoring).  A proposal that does
    not compile or cannot be evaluated is counted in ``n_invalid`` and not recorded; a repeat of
    an expression already scored in this call is counted in ``n_duplicates`` and not recorded
    again.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be an integer >= 1")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be an integer >= 1")
    if min_names < 3 or top < 1:
        raise ValueError("min_names must be >= 3 and top >= 1")
    view = study.research_view(data)
    periods_per_year = analytics.warn_annualization(
        analytics.resolve_periods_per_year(view.timeline, periods_per_year)
    )
    train, cut = _split(view, holdout)
    if len(train.timeline) < _MIN_TRAIN_BARS:
        raise ValueError(f"the research window has fewer than {_MIN_TRAIN_BARS} bars")
    scorer = _Scorer(train, horizon, min_names, None)
    if len(scorer.slots_ic) < 2 or len(scorer.slots_ret) < 2:
        raise ValueError("too few bars with min_names symbols to score candidates")
    ctx = EvalContext(train, vwap=vwap, engine=engine)
    grid_ts = list(scorer.grid)
    history: list[Candidate] = []
    seen: set[str] = set()
    invalid = duplicates = 0
    for _ in range(rounds):
        for text in proposer.propose(tuple(history)):
            try:
                expr = compile_expr(text)
                key = expr.hash()
                if key in seen:
                    duplicates += 1
                    continue
                values = ctx.values(expr)
            except (ExprError, ValueError, RecursionError):
                invalid += 1
                continue
            seen.add(key)
            ics, returns = scorer.score(values)
            stats = _summarise(ics, returns, metric)
            trial = study.record(
                returns,
                config={
                    "kind": "factor",
                    "expr": expr.canonical,
                    "hash": key,
                    "metric": metric,
                    "horizon": horizon,
                    "min_names": min_names,
                },
                kind="custom",
                source=source,
                label=expr.canonical,
                periods_per_year=periods_per_year,
                timestamps=grid_ts,
                data_fingerprint=data_fingerprint,
            )
            history.append(
                Candidate(
                    expr=expr.canonical,
                    hash=key,
                    score=stats["score"],
                    ic_mean=stats["ic_mean"],
                    ic_ir=stats["ic_ir"],
                    sharpe=stats["sharpe"],
                    n_obs=trial.n_obs,
                    trial_seq=trial.seq,
                )
            )
    report = study.report()
    trials = {t.seq: t for t in study.trials(with_returns=False)}
    n_total = report.n_trials
    variance = report.sr_variance
    ranked = sorted(
        (c for c in history if c.score is not None),
        key=lambda c: (-(c.score or 0.0), c.hash),
    )[:top]
    hold = None
    if cut is not None:
        hold = _Scorer(view, horizon, min_names, cut)
        hold_ctx = EvalContext(view, vwap=vwap, engine=engine)
    rows: list[dict[str, Any]] = []
    for rank, c in enumerate(ranked, start=1):
        t = trials[c.trial_seq]
        dsr = (
            analytics.deflated_sharpe_ratio(
                t.sharpe, t.n_obs, t.skew, t.kurtosis, n_total, variance
            )
            if variance is not None
            else None
        )
        hold_ic = None
        if hold is not None:
            ics, _ = hold.score(hold_ctx.values(compile_expr(c.expr)))
            hold_ic = math.fsum(ics) / len(ics) if ics else None
        rows.append(
            {
                "rank": rank,
                "expr": c.expr,
                "hash": c.hash,
                "score": c.score,
                "ic_mean": c.ic_mean,
                "ic_ir": c.ic_ir,
                "sharpe": c.sharpe,
                "dsr": dsr,
                "significant": None
                if dsr is None or report.eligibility == "blocked"
                else dsr >= SIGNIFICANCE,
                "holdout_ic": hold_ic,
                "trial_seq": c.trial_seq,
            }
        )
    cols = [
        "rank", "expr", "hash", "score", "ic_mean", "ic_ir", "sharpe", "dsr", "significant",
        "holdout_ic", "trial_seq",
    ]  # fmt: skip
    notes = [
        "Research proxy: rank-weighted long-short at the close, no costs, no market rules.",
        f"{n_total} trial(s) in study {study.name!r} deflate every dsr value.",
    ]
    if cut is not None:
        notes.append(
            "holdout_ic was read once per leaderboard row after ranking; it is not a lockbox."
        )
    return MiningResult(
        leaderboard=Table.from_rows(rows, cols, name="factor_leaderboard"),
        report=report,
        candidates=tuple(history),
        n_recorded=len(history),
        n_invalid=invalid,
        n_duplicates=duplicates,
        n_trials=n_total,
        rounds=rounds,
        train_range=(from_ns(train.timeline[0]), from_ns(train.timeline[-1])),
        holdout_range=None if cut is None else (from_ns(cut), from_ns(view.timeline[-1])),
        notes=tuple(notes),
    )
