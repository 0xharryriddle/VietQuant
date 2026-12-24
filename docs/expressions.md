# Expressions, processors, cache, screens and factor mining

`vietquant.features.expr` is a safe, Qlib-compatible string DSL for per-bar features and labels.
A tokenizer and recursive-descent parser (no `eval`) turn text such as
`Mean($close, 5) / Mean($close, 20) - 1` into an AST of fixed operators; the same AST runs on a
stdlib evaluator and on an optional NumPy evaluator that agrees with it to `1e-12`.  Around it:
Alpha158 and Alpha360 as expressions, Qlib-style processors, a verified disk cache, expression
universe screens and a budgeted factor-mining loop that counts every candidate in a
[Study](studies.md).

All examples below run as written (they use a seeded synthetic universe).

```python
from datetime import UTC, datetime

from vietquant.data.bars import MarketData, synthetic_universe

_, bars = synthetic_universe(
    ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"],
    start=datetime(2024, 1, 2, tzinfo=UTC),
    periods=200,
    seed=7,
)
data = MarketData.from_bars(bars)
```

## Compile and evaluate

```python
from vietquant.features.expr import compile_expr, compile_label

expr = compile_expr("Mean($close, 5) / Mean($close, 20) - 1")
table = expr.evaluate(data)            # Table: symbol, ts, value (NaN -> None)
print(table.columns, len(table))
print(expr.lookback, expr.lookahead)   # 19 0
print(expr.hash()[:12], expr)          # canonical: Sub(Div(Mean($close,5),Mean($close,20)),1)

label = compile_label("Ref($close, -2) / Ref($close, -1) - 1")   # a target, never an input
print(label.lookahead)                 # 2
```

* `compile_expr(text, *, fields=DEFAULT_FIELDS) -> Expr` raises `ExprError` (a `ValueError`) for
  unknown operators (`Meen` suggests `Mean`), unknown or misspelt fields (`$clsoe`), attributes
  (`$close.shift(1)`), wrong arity, non-literal or non-integer windows, chained comparisons and
  **any negative `Ref`** (it reads the future).  Every message names the column.
* `compile_label(text, *, fields=...)` is the same parser with negative `Ref` allowed.
* `Expr.evaluate(data, symbols=None, *, vwap=None, factor=None, groups=None, eligible=None,
  engine="auto") -> Table` with columns `symbol, ts, value`, rows by symbol then time.  `data` is
  `MarketData` or a `Table` with `symbol`, `ts` (aware datetimes or ns) and the field columns.
* `Expr.evaluate_panel(...) -> Panel` keeps floats (NaN) and per-symbol `ts_ns`.
* `Expr.lookback` is the bars of history before `ts` that can influence the value (`inf` for
  `EMA` and expanding windows); `Expr.lookahead` is `0` for features; `Expr.fields` the `$` fields
  used; `Expr.canonical` / `str(expr)` the normalised functional form; `Expr.hash()` a SHA-256 of
  canonical form + semantics version + custom-operator versions (equal for any spelling).
* `evaluate_many({name: expr_or_text}, data, ...) -> Table` evaluates many expressions in one
  wide table `symbol, ts, <names...>` and shares sub-expressions between them.
* `EvalContext(data, ...)` binds data once; `.panel(expr)` / `.values(expr)` reuse memoised
  sub-expressions across calls (the miner uses it).
* `build_node(op, args, params)` builds a validated AST node programmatically; `list_ops()` lists
  every operator.

### Fields

`$open $high $low $close $volume $vwap`, plus `$factor` if you list it:
`compile_expr("$close * $factor", fields=("close", "factor"))`.  `Bar` has no turnover, so
`$vwap` and `$factor` come from `vwap={symbol: {ts_ns: value}}` / `factor=...` (or a column of
the same name in a `Table`).  `vwap="typical"` substitutes `(high + low + close) / 3`, the same
approximation `alpha158` uses.  Without a source, evaluation raises and says what to pass; there
is no silent default.

### Operators

| Group | Operators |
| --- | --- |
| Arithmetic | `+ - * / **`, unary `-`; `Add Sub Mul Div Power Neg` |
| Comparison (1.0 / 0.0; NaN compares false) | `> >= < <= == !=`; `Gt Ge Lt Le Eq Ne` |
| Logic | `& \| ~` and `and or not` (bind looser than comparisons, so `$a > 1 & $b > 2` works); `And Or Not` |
| Element-wise | `Abs Sign Log Greater Less If(c, a, b) Mask(x, c)` (`Mask` is NaN where `c` is false) |
| Time series | `Ref(x, k)`, `Delta(x, n)` |
| Rolling (window `n`, `0` = expanding) | `Sum Mean Var Std Skew Kurt Max Min Med Mad Count Rank IdxMax IdxMin Slope Rsquare Resi WMA EMA`, `Quantile(x, n, q)` |
| Rolling pairs | `Corr(x, y, n)`, `Cov(x, y, n)` |
| Cross-sectional (per timestamp) | `CSRank(x[, "group"])` percentile in (0, 1], `CSRankDesc(x[, "group"])` 1 = largest, `CSZScore`, `CSDemean`, `CSNeutralize(x, "group")` |

Semantics follow Qlib's `qlib.data.ops` as pandas evaluates them with `min_periods=1`: a window
is defined from one observation; NaN and `±inf` are skipped; `Std/Var/Cov/Corr` use `ddof = 1`;
`Skew`/`Kurt` are the bias-corrected sample statistics (windows `>= 3` / `>= 4`); `Rank` is the
average-tie percentile of the current value; `Slope/Resi/Rsquare` regress the finite values on
their positions `0..n-1` in the window, so a missing bar keeps its position, as Qlib's
`rolling.pyx` does (on `1, 2, NaN, 4, 5` the slope is 1, not the 1.4 of the four values renumbered);
`Rsquare` and `Corr` are NaN where an input's rolling std is `<= 2e-5`; division is IEEE.
`CSRankDesc($close * $volume) <= 100` is "top 100 by traded value"; `CSRank` is ascending.
Group maps are passed as `groups={"sector": {"AAA": "tech", ...}}`; a symbol without a label
raises.

```python
sector = {"AAA": "x", "BBB": "x", "CCC": "y", "DDD": "y", "EEE": "z", "FFF": "z"}
neutral = compile_expr('CSNeutralize(Mean($close, 5) / $close, "sector")').evaluate(
    data, groups={"sector": sector}
)
ranked = compile_expr("CSRank(Std($close, 10) / $close)").evaluate(data)
```

### Differences from Qlib (deliberate)

* `Ref(x, 0)` is `x` (Qlib returns the first loaded value, which depends on where loading
  starts); `Delta(x, 0)` is rejected.
* `WMA` is the linearly weighted mean (weights `1..n`, newest heaviest, summing to one).  Qlib's
  current source returns `np.nanmean(w * x)`, which divides by the window a second time; that
  is not reproduced.
* `EMA` is pandas `ewm(span=n, adjust=True)` over the whole history (`0 < n < 1` is `alpha=n`);
  `Rank` and `Resi` are NaN when the current value is missing; `IdxMax/IdxMin` count positions in
  the raw window.
* `Mask(x, cond)` masks by a condition; Qlib's `Mask(feature, instrument_regex)` and
  `ChangeInstrument` are not supported.
* Each symbol's own bar sequence is its series (Qlib uses a shared calendar with NaN days).
* Values are `float`, not `Decimal`.

### Custom operators

```python
from vietquant.features.expr import register_op, unregister_op

register_op("Spread", lambda v: max(v) - min(v), window=None, version="1")   # Spread(x, n)
register_op("Square", lambda x: x * x)                                       # element-wise
print(compile_expr("Spread($close, 10) / Square($close)").evaluate(data).head(1))
unregister_op("Spread"); unregister_op("Square")
```

`register_op(name, fn, window=0, *, arity=1, version="")`: `window=0` is element-wise
(`fn(*values)`), `window=k` a rolling operator with fixed window `k` (`fn(finite_values)`),
`window=None` a rolling operator whose window is the last literal argument.  `version` joins the
expression hash so a changed implementation invalidates cached values.  Custom operators run in
Python on both engines.

### Engines

`engine="python"` is stdlib only.  `engine="numpy"` (extra `vietquant[fast]`) vectorises every
rolling operator over sliding windows and returns the same numbers (tested to `1e-12`; `EMA`, custom
operators and cross-sectional operators share the Python code).
`engine="auto"` (default) uses NumPy when it is importable.  A missing NumPy raises an error
naming `vietquant[fast]`.  Measured on the 3-symbol, 120-bar Alpha158 fixture: 0.11 s stdlib vs
0.045 s NumPy for all 158 features (one run on one machine; the gap grows with series length).

## Alpha158 and Alpha360

```python
from vietquant.features.alpha158_expr import alpha158_expr, alpha158_expressions
from vietquant.features.alpha360 import alpha360, alpha360_names

print(alpha158_expressions()["RSV5"])          # ($close-Min($low, 5))/(Max($high, 5)-Min($low, 5)+1e-12)
panel = alpha158_expr(data, label=True)        # symbol, ts, 158 features, LABEL0
wide = alpha360(data, window=60)               # symbol, ts, CLOSE59 ... VOLUME0 (360 columns)
print(len(alpha360_names()), wide.columns[2], wide.columns[-1])
```

`alpha158_expr(data, *, symbols=None, config=None, vwap="typical", label=False, engine="auto")`
equals `features.alpha158.alpha158` to `1e-12` (tested for both engines, with and without a
`vwap` map, default and custom config) and matches Qlib's own golden values to float32 precision.
Alpha360 is documented in [alpha158.md](alpha158.md#alpha360).

## Processors

`vietquant.features.processors` has Qlib's processors with a strict `fit(train)` /
`transform(any)` split: `CSZScoreNorm` (`method="zscore"|"robust"`), `CSRankNorm`,
`RobustZScoreNorm`, `ZScoreNorm`, `MinMaxNorm`, `Fillna`, `CSZFillna`, `ProcessInf` and
`DropnaLabel`, and a `Pipeline`.

```python
from vietquant.features.processors import (
    DropnaLabel, Fillna, Pipeline, ProcessInf, ZScoreNorm,
)

panel = alpha158_expr(data, label=True, config={"kbar": {}, "rolling": {"windows": [5, 20]}})
cut = len(panel) * 3 // 4
train = type(panel)({c: panel[c][:cut] for c in panel.columns})
test = type(panel)({c: panel[c][cut:] for c in panel.columns})
pipe = Pipeline([ProcessInf(), ZScoreNorm(), Fillna(), DropnaLabel()]).fit(train)
x_train = pipe.transform(train)                 # drops rows without a label
x_live = pipe.transform(test, infer=True)       # keeps unlabeled rows; train-only steps are skipped
```

* Stateless processors use only the row's own `ts` (or nothing); stateful ones learn column
  statistics in `fit(train)` and `transform` never refits, so test data cannot leak in.
  `transform` before `fit` raises `NotFittedError`.  `Pipeline.fit` fits each step on the output
  of the previous one.
* `columns=None` means every column except `symbol`, `ts` and the label columns (names starting
  `LABEL` or `fwd_ret_`); pass `columns=[...]` to be explicit.
* `CSRankNorm` is `(pct_rank - 0.5) * 3.46`; `RobustZScoreNorm` is
  `(x - median) / ((MAD + 1e-12) * 1.4826)` clipped to `[-3, 3]`; `ZScoreNorm` uses the
  population std; constant training columns are left unchanged (as Qlib).
* `Pipeline.to_dict()` / `Pipeline.from_dict()` round-trip configuration and fitted statistics as
  JSON-safe data.
* `features.alpha360.default_processors()` returns Qlib's default Alpha360 `(infer, learn)`
  pipelines.

## Disk cache

```python
import tempfile
from vietquant.features.cache import ExprCache

cache = ExprCache(tempfile.mkdtemp())
a = cache.evaluate("Mean($close, 20) / $close", data)     # computed and stored
b = cache.evaluate("Mean($close, 20) / $close", data)     # read, verified, identical bits
print(cache.stats)                                        # hits=1 misses=1 corrupt=0 writes=1
```

`ExprCache(directory=None, *, max_bytes=None, strict=False)`; the default directory is
`$VIETQUANT_CACHE_DIR` or `~/.vietquant/cache/expr`.  `evaluate`, `evaluate_panel`, `key`,
`clear`, `len(cache)` and `stats` (`hits, misses, corrupt, writes`).  The key hashes the
expression (`Expr.hash()`), the data fingerprint (`vietquant.experiments.fingerprint`), the symbol
list, the concrete engine and the `vwap`/`factor`/`groups`/`eligible` inputs.  Every read checks
the magic, the key, the row counts and a SHA-256 of the payload; a failing entry is counted in
`stats.corrupt`, deleted and recomputed (`strict=True` raises `CacheError`).  Floats are stored as
raw bytes, so a hit equals a recompute with the same engine bit for bit.  `max_bytes` evicts the
least recently used entries.  Limits: hashing a large `MarketData` happens on every call (pass
`fingerprint=` to reuse one); the cache cannot see a file that changed without being reloaded.
Version 2 ignores older cache keys, including entries made with an explicit fingerprint. Recompute any `fingerprint=` value with the new version after reloading the data. This argument is a caller guarantee, not a verification step.

## Universe screens

```python
from vietquant.data.screen import screen

liquid = screen(data, "Mean($close * $volume, 20) > 1e6")
top3 = screen(data, "CSRankDesc(Mean($close * $volume, 20)) <= 3", lag=1)
ts = data.timeline[100]
print(top3.members(ts))                       # symbols passing as known at that bar
print(len(top3.filter(panel)))                # rows of a feature panel kept by the screen
```

`screen(data, expression, *, symbols=None, universe=None, index=None, tz=UTC, lag=0, vwap=None,
factor=None, groups=None, engine="auto") -> ScreenResult`.  The expression must be a feature (a
label is rejected); a bar passes when the value is finite and nonzero.  It is point in time:
nothing after `ts` is read.  With `universe=` (and `index=`) only symbols listed (or index
members) on the bar's date can pass and they are the only names cross-sectional ranks see.
`lag=1` uses the screen computed one bar earlier (listing status is still read at the decision
bar).  `ScreenResult` has `members(ts, asof=True)`, `is_member`, `eligible()` (pass to
`evaluate(eligible=...)`), `to_table()`, `filter(table)` and `counts()`.  Limits: NaN fails the
screen; an unlisted-in-universe data symbol raises.

## Factor mining

```python
from vietquant.research.mining import GrammarRandom, Mutator, mine
from vietquant.research.study import Study

study = Study.open("expr-demo", path="/tmp/expr-demo.db")
result = mine(study, data, GrammarRandom(seed=1, depth=2, batch=8), rounds=5,
              metric="rank_ic", holdout=0.25, min_names=3, top=3,
              periods_per_year=252)  # synthetic calendar-day bars of a 252-day year
print(result.n_recorded, result.n_invalid, result.n_duplicates, result.report.verdict)
print(result.leaderboard.columns)
```

`mine(study, data, proposer, *, rounds, metric="rank_ic", horizon=1, holdout=None, min_names=5,
top=10, engine="auto", vwap=None, source="mining", periods_per_year=None) -> MiningResult`.
`periods_per_year=None` infers the trials' clock from the bar spacing (252 for daily bars). `mine` cannot tell real bars from synthetic ones, so daily bars on every day of the week get 252 too, with a `UserWarning`; pass `periods_per_year=365` for a market that trades every day, or 252 for calendar-day synthetic bars. The MCP `factor_mine` tool, the app, the REST server and `vietquant factor mine` know the source and pass 365 for real data.

* **Every valid new candidate is one trial** of `study` (kind `custom`) with its per-bar
  long-short return series, so `study.report()` deflates the best by the true count.  Proposals
  that do not compile or evaluate are counted in `n_invalid`; repeats in `n_duplicates`.
* **Scoring** is a research proxy: `rank_ic` is the mean cross-sectional Spearman correlation of
  the factor with the next-`horizon` return; the recorded return series is the dollar-neutral
  rank-weighted portfolio on next-bar returns at the decision bar, without costs.  `ic_ir` and
  `sharpe` are the other metrics.  Orientation is not flipped after the fact: `Neg(x)` is a
  different candidate.
* **Holdout**: a fraction, datetime or ns cutoff.  Candidates are proposed, scored and recorded on
  earlier bars only (labels are cut at the boundary); the leaderboard reads each top candidate's
  holdout IC once after ranking, which is not a lockbox.  A sealed study's lockbox is always
  excluded through `Study.research_view`.
* **Leaderboard** columns: `rank, expr, hash, score, ic_mean, ic_ir, sharpe, dsr, significant,
  holdout_ic, trial_seq`; `dsr` is the candidate's Deflated Sharpe probability against *all*
  trials in the study.
* **Proposers** take explicit seeds: `GrammarRandom(seed, *, depth=3, fields, windows, batch=8,
  motif_rate=0.3, cross_sectional=True)` draws random trees plus alpha motifs;
  `Mutator(seed, *, parents=3, batch=8, generator=None)` changes a window, field, operator or
  subtree, wraps, or crosses over the best candidates (random trees until it has any).
  `make_proposer("grammar_random" | "mutate" | {...}, seed=...)` builds them from config; any object
  with `propose(history) -> list[str]` works (e.g. an LLM wrapper).

Tested with fixed seeds: a planted factor (`Div(Mean($volume,5),Mean($volume,20))`, returns
loading on it) is in the top 3 of the leaderboard and holds out of sample, and on pure noise with
about 500 random expressions the study verdict is `not_significant` and no leaderboard row
passes the DSR.  That is a property of the tested worlds, not a promise for yours.

## CLI

`vietquant factor eval EXPR --data bars.csv [--symbols A,B] [--label] [--vwap typical]
[--engine auto|python|numpy] [--cache [DIR]] [--tail N] [--out file.csv]` prints or writes
`symbol,ts,value`.  `vietquant factor mine --data bars.csv --study NAME [--store db]
[--proposer grammar_random|mutate] [--seed N] [--rounds N] [--batch N] [--depth N]
[--metric ...] [--horizon N] [--holdout F] [--min-names N] [--top N] [--json] [--out lb.csv]`.
Errors exit with status 2 and a one-line message.

## Limits / not modelled

* Float arithmetic, not `Decimal`; the engine is for research and modelling, not accounting.
* The stdlib evaluator is O(T x window) per rolling operator; use `engine="numpy"` for long
  series.
* Mining results are a screening aid under a research proxy (no costs, closes assumed
  tradable, no VN market rules).  They are deflated only for what is recorded in the study.
* No `$vwap` or turnover on `Bar`; supply it or accept `vwap="typical"`.
* Qlib's instrument-regex `Mask`, `ChangeInstrument` and `TResample` are not implemented.
