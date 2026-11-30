# Strategy audits: look-ahead and recursive-indicator checks

The backtest engine is causal: a strategy sees bars up to `ctx.ts_ns` and its orders fill no earlier than the next bar. Strategy *code* can still leak. A signal panel computed from the whole sample, `shift(-1)`, a full-sample z-score, a global maximum, or a closure over data that reaches past the current bar all give a backtest information it could not have had. Two audits, modelled on freqtrade's `lookahead-analysis` and `recursive-analysis`, catch these. They live in `vietquant.research.lookahead` and in the `vietquant audit` command.

## 1. Look-ahead analysis

`audit_lookahead` runs the backtest on all the data and records, per timestamp, the orders the strategy submitted and the values it passed to `ctx.record`. For each sampled decision time `t` it re-runs the same config on data **truncated at `t`**, with a fresh strategy built from the truncated data, and compares what the strategy decided at `t`. Causal code decides the same thing with or without the future; a difference means the decision at `t` used data after `t`.

```python
from datetime import UTC, datetime
from decimal import Decimal

from vietquant.backtest.engine import BacktestConfig
from vietquant.backtest.strategy import Context, Strategy, build_strategy
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.research.lookahead import audit_lookahead

instruments, bars = synthetic_universe(
    ["AAA", "BBB"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=200, seed=3
)
data = MarketData.from_bars(bars)
config = BacktestConfig(initial_cash=Decimal(1_000_000))

clean = audit_lookahead(
    lambda data: build_strategy("sma_crossover", {"fast": 5, "slow": 20}),
    data, instruments, config, n_signals=10, seed=1,
)
print(clean.status)          # pass


class PeekNextClose(Strategy):
    """Biased on purpose: precomputes 'tomorrow is up' from the data it was built with."""

    name = "peek_next_close"

    def __init__(self, data: MarketData) -> None:
        super().__init__()
        self.up = {
            (s, a.ts_ns)
            for s in data.symbols
            for a, b in zip(data.rows(s), data.rows(s)[1:])
            if b.close > a.close
        }

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.symbols:
            ctx.order_target_percent(symbol, 0.3 if (symbol, ctx.ts_ns) in self.up else 0.0)


biased = audit_lookahead(PeekNextClose, data, instruments, config, n_signals=10, seed=1)
print(biased.status)         # biased
print(biased)                # summary with the first offending timestamp per field
```

### `audit_lookahead`

`audit_lookahead(strategy_factory, data, instruments, config, *, n_signals=20, n_quiet=None, min_signals=5, seed=0, tolerance=1e-9) -> LookaheadReport`

- `strategy_factory`: called as `factory(data)` when it has a required positional parameter, else `factory()`; it must return a **fresh** `Strategy`. Receiving the data of each run is the point: a strategy that precomputes from `data` is audited on exactly what it would have seen at `t`. Do not close over the full data set. A ready `Strategy` instance is also accepted and reused for every run, which is only right for strategies that hold no data-derived state.
- `n_signals`: timestamps *with orders* to sample. `n_quiet` (default `max(1, n_signals // 4)`): timestamps without orders, which catch a feature that is biased while the strategy happens not to trade. Sampling uses `seed`. Each sample costs one truncated backtest, so the audit runs `n_signals + n_quiet + 1` backtests.
- Candidates are the decision times at which every symbol has started, excluding the last timestamp (where truncation changes nothing). A symbol that has not started yet would otherwise be absent from the truncated data and change `ctx.symbols`.
- Orders are compared exactly (symbol, signed quantity, type, limit, tag); recorded values to `tolerance` (relative and absolute).
- `status`: `"biased"` if any sampled decision differs; `"inconclusive"` if none differs but fewer than `min_signals` timestamps carried orders (a strategy that never trades cannot be shown to be clean); otherwise `"pass"`.

`LookaheadReport` fields: `status`, `message`, `n_decision_times`, `n_order_times`, `n_sampled`, `n_runs`, `biased_entry_signals`, `biased_exit_signals`, `biased_quiet` (distinct sampled timestamps that differed, by kind: an *entry* opens or adds to a position, an *exit* reduces it), `biased_fields` (one `FieldBias(field, first_ts_ns, count)` per differing field, where `field` is `"orders"` or a name passed to `ctx.record`, so a strategy that records its features gets per-column attribution), `differences` (every `Difference(ts_ns, field, category, full, truncated)`), and `to_dict()` / `str()` for JSON and text.

Lower-level helpers: `record_decisions(factory, data, instruments, config) -> DecisionLog` runs one backtest and returns the logged orders and records per timestamp; `truncate(data, config, end_ns)` returns the truncated data and a config limited to the symbols still present.

### What it cannot see

- Leakage that does not change when the later data is removed. A signal file written offline by a model trained on the future (for example the `signals_file` of an ML strategy) is identical in the truncated run. Audit such files with a purged walk-forward evaluation instead.
- A peek through state the audit does not control, such as a module-level global holding the full series (`UP = {...}` computed once, read as `ctx.ts_ns in UP`). The factory receives truncated data, but the global is the same object in every run, so the decision at `t` is identical and the status is `pass`. Replacing the future bars with shuffled or reversed prices does not help either, because the strategy never reads the replaced data. No black-box re-run can detect this; build every precomputed signal inside the factory from its `data` argument (as `PeekNextClose` does), and review globals by hand.
- Differences that only appear in order *fills* (for example limit orders resting beyond `t`): the audit compares decisions at `t`, not later fills.
- Backward-adjusted prices: an adjustment pipeline that rescales history on every ex-date makes older prices depend on later corporate actions. The audit is only right if your factory applies the adjustment to the data it is given, as of that data's last date.
- The engine's end-of-data close of a delisted position fires after the last bar; the audit ignores orders a strategy places in response to it.

## 2. Recursive analysis

A recursive indicator (EMA, RSI, Wilder smoothing, anything that carries state) keeps a memory of where its history began, so its value depends on how many bars it was warmed up with. If a strategy declares a warm-up of 20 bars but its indicator needs 100 to converge, the first trades of every backtest are decided on values that would differ with more history. `audit_recursive` measures this.

At `n_points` evenly spaced evaluation bars `e` the feature is computed from the full history up to `e` (the reference) and from a window of only the latest `s` bars for each `s` in `startups` and for the declared `warmup`. A field **deviates** at `s` when `|value − reference| > tolerance × max(|reference|, 1e-12)`, or when it is missing from the window. A field is **biased** when it deviates at `warmup`.

```python
from datetime import UTC, datetime

from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features import indicators
from vietquant.research.lookahead import audit_recursive, indicator_feature

_, bars = synthetic_universe(["AAA"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=400, seed=2)
data = MarketData.from_bars(bars)

ema20 = indicator_feature(indicators.ema, 20)
too_short = audit_recursive(ema20, data, warmup=22, startups=(22, 50, 100, 200))
enough = audit_recursive(ema20, data, warmup=200, startups=(50, 100, 200))
print(too_short.status, enough.status)      # biased pass
print(too_short)
```

For an EMA with smoothing `α` that starts at the first value of its window, the deviation after a window of `s` bars is exactly `(1 − α)^(s − 1) × |x₀ − EMA_full(start)|`: it decays geometrically, which the table shows as a falling row. The tests assert that closed form.

### `audit_recursive`

`audit_recursive(feature_fn, data, *, warmup, startups=(50, 100, 200, 500, 1000), n_points=5, tolerance=1e-4) -> RecursiveReport`

- `feature_fn(window: MarketData) -> {name: value at the window's last bar}`. It is called with a window ending at each evaluation bar. Startups at or beyond the number of bars are dropped (`report.startups` shows what ran).
- `indicator_feature(indicator, *args, field="close")` wraps a list-in, list-out indicator such as `indicators.ema`: `indicator_feature(indicators.ema, 20)` evaluates `ema(closes, 20)` for each symbol and returns the last value under the symbol's name. Tuple-valued indicators give `"SYMBOL[i]"`; undefined (`None`/NaN) values are left out, so they count as missing.
- `strategy_feature(strategy_factory, instruments, config)` backtests a strategy on the window and returns what it recorded with `ctx.record` at the window's last bar, so any strategy that records its indicators can be audited.
- `RecursiveReport`: `status` (`"pass"` or `"biased"`), `warmup`, `startups`, `tolerance`, `eval_ts_ns` and one `FieldRecursion` per field: `deviation_pct` (the largest relative deviation, in percent, per startup), `min_safe_startup` (the smallest startup from which every longer one is within tolerance; `None` if even the longest deviates), `biased`, and `first_ts_ns`, the earliest evaluation timestamp at which the field deviated at `warmup`. `to_dict()` and `str()` are available.
- A feature that depends on how much history is visible without converging (for example `close / max(window)`) is never safe: its `min_safe_startup` is `None`.

## 3. Command line

```
vietquant audit lookahead CONFIG [--n-signals N] [--n-quiet N] [--min-signals N]
                                 [--seed S] [--tolerance T] [--json]
vietquant audit recursive CONFIG [--warmup N] [--startups 50,100,200] [--n-points N]
                                 [--tolerance T] [--indicator NAME:PARAM]...
                                 [--feature MODULE:CALLABLE] [--json]
```

`CONFIG` is the JSON accepted by `vietquant lab` backtests (`data`, `strategy`, `account`, `costs`, ...); the strategy is rebuilt from the config for each truncated run. Exit codes: `0` pass, `1` biased, `3` inconclusive, `2` invalid input.

`audit recursive` audits, in order of precedence: each `--indicator` (`sma`, `ema`, `wma` or `rsi` on the close, for example `ema:20`), the `--feature` callable (it imports your module), or, with neither, the values the strategy records with `ctx.record`. The built-in strategies record nothing, so give `--indicator` or `--feature` for them. `--warmup` defaults to the largest of the strategy's `warmup`, `slow`, `lookback`, `window`, `period`, `span` or `long` parameters.

**Limits / not modelled.** A pass is evidence on the sampled timestamps, not a proof: raise `--n-signals` for more confidence. The audit finds dependence on data after the decision time, not other kinds of bias (survivorship, selection, overfitting): see [Methodology](methodology.md) for those.

## 4. Backtest diagnostics

`vietquant.research.diagnostics.diagnose(result, instruments, *, limit=10, seed=0)` reads one `BacktestResult` and returns `{"findings": [...], "truncated": n}`. `lab.summarize` puts it under `summary["diagnostics"]` and the MCP `backtest` tool returns it as `diagnostics`. A finding is `{id, severity, title, evidence: {count, samples}, fix}`; `severity` is `high`, `warn` or `info`, `samples` holds at most five strings. Findings are sorted by severity, capped at `limit`, and `truncated` counts those dropped. The checks use only what the result records and are deterministic (the bootstrap is seeded); a check whose input is missing is skipped.

| id | fires when | severity |
| --- | --- | --- |
| `few_trades` | fewer than 30 round trips (adds the minimum track record length when the Sharpe is positive) | `warn`; `high` below 10 |
| `concentration` | the top 3 trades make more than 50% of a positive total P&L (5+ trades) | `warn`; `high` if the top 1 does |
| `lucky_curve` | more than 20% of 400 block-bootstrapped (block 5) return paths have Sharpe at most 0, for a run with a positive Sharpe | `warn`; `high` above 40% |
| `limit_locked_attempts` | orders rejected outside the daily price band | `warn` |
| `t2_blocked` | sells rejected because the shares were not settled (T+n) | `warn` |
| `lot_rejections` | orders rejected on lot or odd-lot rules | `warn` |
| `leverage_rejects` | orders rejected by `max_leverage` | `warn` |
| `margin_calls` | margin call, unmet call or deficit events | `high` |
| `high_turnover` | fees plus tax exceed 50% of the gross profit | `warn`; `high` at 100% or more |
| `idle_capital` | mean gross exposure below 20% of equity | `warn` |
| `benchmark_beats_strategy` | a benchmark exists, returned more, with lower volatility | `warn` |
| `warmup_trades` | fills within the first N bars, N the largest of the `warmup`, `slow`, `lookback`, `window`, `period`, `span`, `long` params | `warn` |
| `param_count` | more than 10 strategy parameters | `warn` |
| `crisis_periods` | the run covers 2008 GFC, 2020-02-20..2020-04-30, 2022 or VN 2022-04..2022-11 (at least 5 bars): return and drawdown per window | `info` |

**Limits / not modelled.** Orders held back by a price lock stay pending and are not recorded as rejections, so `limit_locked_attempts` counts only band rejections. A clean list is not a proof of a sound strategy; it only means none of these known traps was found.
