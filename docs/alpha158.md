# Alpha158

`vietquant.features.alpha158` is [Qlib's Alpha158](https://github.com/microsoft/qlib) in pure
Python: the same 158 feature names, in the same order, with the same formulas and the same
operator semantics.  It needs no NumPy, pandas or Qlib, and its agreement with Qlib is checked in
the test suite against values produced by Qlib's own expression engine.

## Usage

```python
from datetime import UTC, datetime

from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features.alpha158 import alpha158, alpha158_names

_, bars = synthetic_universe(
    ["AAA", "BBB"], start=datetime(2024, 1, 2, tzinfo=UTC), periods=250, seed=7
)
data = MarketData.from_bars(bars)
panel = alpha158(data, label=True)        # symbol, ts, KMID ... VSUMD60, LABEL0
print(len(alpha158_names()))              # 158
print(panel.columns[2:6])                 # ('KMID', 'KLEN', 'KMID2', 'KUP')
```

`alpha158(data, *, symbols=None, config=None, vwap=None, label=False)` returns a
[`Table`](python-api.md) with one row per `(symbol, ts)` (rows by symbol, then time).  It uses
the `symbol` / `ts` keys of `features.panel`, so the panel helpers compose with it:
`restrict_to_universe(panel, universe, index=...)` keeps only point-in-time members, and the
`universe=` / `fundamentals=` arguments of `features.panel.compute_features` join the same way
(listings and announced fundamentals are applied by `ts`; Alpha158 itself is computed from each
symbol's full history, so a delisted name is windowed correctly up to its last bar).

* `config` has the shape of `Alpha158DL.get_feature_config`: sections `kbar`, `price`
  (`windows`, `feature`), `volume` (`windows`) and `rolling` (`windows`, `include`, `exclude`).
  `None` is Qlib's default (9 + 4 + 29 x 5 = 158 features).
* `vwap={symbol: {ts_ns: value}}` supplies Qlib's `$vwap` field.  Without it the typical price
  `(high + low + close) / 3` stands in; this is an approximation and only the `VWAP<d>` price
  columns depend on it.
* `label=True` appends `LABEL0 = Ref($close, -2) / Ref($close, -1) - 1`.  It looks two bars
  ahead: it is a target, never an input, and a split needs an embargo of at least two bars.

## Semantics worth knowing

* Rolling operators use `min_periods=1`: a feature is defined from a shorter window before `w`
  bars exist.  Cells that Qlib leaves NaN are `None` (`Std` of one point, `Slope` of one point,
  `Ref` before bar `d`, flat-input `Rsquare` / `Corr`).
* `Rsquare` and `Corr` are NaN when the rolling standard deviation of an input is `<= 2e-5`
  (absolute, in input units, so it depends on the price scale; this is Qlib's behaviour).
* `+-inf` and NaN are skipped inside rolling windows (pandas does the same), `x / 0` is IEEE.
  The golden data includes a zero-volume bar and a flat-price stretch.
* Causality: every feature at `ts` uses bars at or before `ts` (tested by recomputing on a
  truncated history).

## Measured parity with Qlib

Qlib 0.9.7 (NumPy 2.5.5, pandas 3.1) computed Alpha158 plus `LABEL0` for 3 seeded synthetic
symbols x 120 trading days (one bar with zero volume, one 12-bar flat stretch), through the real
`.bin` provider and `D.features`.  Inputs are exactly float32 values.  The fixtures
`tests/fixtures/alpha158/{ohlcv.csv,vwap.csv,golden.json}` hold the input, Qlib's output for
every row of the first 14 days, every fifth later row and the rows 59, 60, 61 and 119 (all 158 columns and the label),
and a second run with a custom config (price windows 0..2, volume windows 0..2, rolling windows 3
and 7 without `ROC`, `CORR`).  Regenerate with (needs `pyqlib`, run in its own environment):

```bash
python tools/gen_alpha158_golden.py
```

Qlib stores and computes elementwise in float32 while this module uses float64, so the test
asserts `|ours - qlib| <= atol + rtol * |qlib|` with `rtol = 1e-4`, `atol = 1e-6`.  Measured
maxima (default config; absolute / relative for `|value| > 1e-3`):

| family | max abs | max rel |
| --- | --- | --- |
| `KMID KLEN KMID2 KUP KUP2 KLOW KLOW2 KSFT KSFT2` | 5.7e-8 | 9.2e-8 |
| `OPEN HIGH LOW VWAP` (price/close) | 1.1e-7 | 1.1e-7 |
| `ROC MA MAX MIN QTLU QTLD RSV` | 1.8e-7 | 1.1e-7 |
| `STD BETA RSQR RESI` | 5.5e-8 | 1.1e-7 |
| `RANK IMAX IMIN IMXD CNTP CNTN CNTD` | 4.4e-8 | 8.6e-8 |
| `SUMP SUMN SUMD VSUMP VSUMN VSUMD` | 5.6e-8 | 1.1e-7 |
| `VMA VSTD` | (huge: `/ (0 + 1e-12)` on the zero-volume bar) | 9.7e-8 |
| `WVMA` | 1.1e-5 | 4.4e-5 |
| `CORR` | 1.3e-6 | 5.8e-5 |
| `CORD` | 8.9e-6 | 1.9e-4 |
| `LABEL0` | 5.9e-8 | 4.4e-5 |

Everything except the two correlation families agrees to float32 rounding (about 1e-7 relative).
`CORD` correlates `close / Ref(close, 1)` (about 1 +- 0.02) with a log volume ratio; Qlib rounds
that ratio to float32 (a 6e-8 grid), which is amplified by `1 / std`.  The test therefore allows
`CORD` `atol = 2e-5`, `rtol = 2e-3`.  Rounding the ratio and the log to float32 reproduces Qlib's
`CORD5` to 5e-8, so the gap is Qlib's float32 noise, not a formula difference.

## Limits

* Qlib uses a shared calendar and NaN for a symbol's missing days; here each symbol's own bar
  sequence is the series.  Symbols with gaps differ from Qlib on those bars.
* `Rolling(x, 0)` (expanding) and fractional (EWM) windows are not supported; windows are
  integers `>= 1` (price/volume windows may be 0).
* `$vwap` is approximated unless provided; no turnover field exists on `Bar`.
* Cost is O(T x w) per feature with plain Python lists; 158 features over a long, wide universe
  is slow compared with Qlib's vectorised/Cython engine.  Compute once and cache the `Table`.
* Quantities are `float`, not `Decimal`: the panel is for modelling, not accounting.

## Alpha360

`vietquant.features.alpha360` is [Qlib's Alpha360](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py)
(`Alpha360DL.get_feature_config`, read 2026-11) on the [expression engine](expressions.md): for
each of `CLOSE OPEN HIGH LOW VWAP` and `i = 59 .. 1`, `Ref($field, i)/$close`, and `$field/$close`
for `i = 0`; for volume `Ref($volume, i)/($volume+1e-12)` and `$volume/($volume+1e-12)`.  So every
price is normalised by the **latest close** and volume by the **latest volume**: `CLOSE0` is 1 and
`VOLUME0` is 1 for any nonzero volume.  Columns run `CLOSE59 .. CLOSE0, OPEN59 .. OPEN0, HIGH,
LOW, VWAP, VOLUME59 .. VOLUME0` (360).

```python
from datetime import UTC, datetime

from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features.alpha360 import alpha360, alpha360_expressions, default_processors

_, bars = synthetic_universe(["AAA", "BBB"], start=datetime(2024, 1, 2, tzinfo=UTC), periods=120, seed=3)
data = MarketData.from_bars(bars)
table = alpha360(data, label=True)            # symbol, ts, 360 features, LABEL0
print(alpha360_expressions()["CLOSE59"])      # Ref($close, 59)/$close
infer, learn = default_processors()           # Qlib handler defaults (fit `infer` on train only)
```

`alpha360(data, *, symbols=None, window=60, vwap="typical", label=False, engine="auto")`;
`window` is a parameter (60 is Qlib's).  Warm-up cells before `window - 1` bars of history are
`None` (Qlib: NaN).  `$vwap` is the `(high + low + close) / 3` stand-in unless you pass
`vwap={symbol: {ts_ns: value}}`.  The default Qlib handler applies `ProcessInf, ZScoreNorm,
Fillna` for inference and `DropnaLabel` plus a cross-sectional z-score of `LABEL0` for learning;
`default_processors()` builds those as `Pipeline`s.

Measured parity with Qlib 0.9.7 (float32): the same seeded
fixtures as Alpha158 (`tests/fixtures/alpha158/{ohlcv,vwap}.csv`) went through Qlib's real `.bin`
provider and `D.features` with `Alpha360DL.get_feature_config()` plus `LABEL0`; the golden is
`tests/fixtures/alpha360/golden.json` (every row of the first 4 days, every 7th later row and rows
58-61 and the last, all 360 columns and the label, 3 symbols).  Regenerate with
`python tools/gen_alpha360_golden.py` in an environment with `pyqlib`
(`uv venv -p 3.11 /tmp/vqq && uv pip install -p /tmp/vqq/bin/python pyqlib==0.9.7`).
`tests/test_expr_alpha158.py::test_alpha360_matches_qlib_golden` asserts
`|ours - qlib| <= 1e-6 + 1e-4 * |qlib|` for both engines on the 18,954 non-warm-up cells per
engine, with NaN positions identical.  Measured maxima: price families `CLOSE OPEN HIGH LOW VWAP`
2.1e-7 absolute / 1.1e-7 relative, `VOLUME` 1.0e-7 relative (absolute is huge on the zero-volume
bar, where `x / (0 + 1e-12)` is 4e10), `LABEL0` 5.9e-8 absolute.  No formula discrepancy was found;
the gap is Qlib's float32 rounding.  With `qlib` importable, two further tests assert that all
360 / 158 field strings of `Alpha360DL` / `Alpha158DL` parse to the same expression hashes as
ours (run once against 0.9.7: 2 passed).
