# Hot path: book → signal → order intents

`vietquant.hft.hotpath` is the part of a crypto market maker that has to be fast: it keeps the L2
book of one instrument, computes two short-horizon signals, decides where to quote and throttles
the orders it asks for. It is **sans-IO**: it does no network, reads no clock and has no
randomness. You feed it events with a timestamp and it returns *intents* (place, cancel,
replace); a broker shell sends them. The same code exists twice with **identical integer
arithmetic**: a pure-Python reference (`PyHotPath`) and a Rust core (`NativeHotPath`, in
`rust/vietquant-core`). Tests feed both the same seeded tapes and require the same intents.

Prices are integer ticks, sizes are integer lots, time is integer nanoseconds. Signals and quote
offsets are fixed point with scale `SCALE = 1_000_000`, and every division floors (`//` in
Python, `div_euclid` on `i128` in Rust), so there is no floating-point rounding to differ
between the two implementations.

```python
from vietquant.hft.hotpath import HotPathConfig, make_hotpath, BID, ASK

hp = make_hotpath(HotPathConfig(half_spread=1_500_000, order_lots=2, max_inventory=20,
                                min_requote_ns=1_000_000, max_orders_per_sec=10))
print(hp.backend)
t = 1_000_000_000
print(hp.on_depth(t, BID, 9_999, 12))           # one side only: nothing to quote against
print(hp.on_depth(t, ASK, 10_001, 9))           # both sides placed
print(hp.on_depth(t + 10_000, ASK, 10_002, 15)) # a level behind the best: no intent
hp.on_depth(t + 2_000_000, ASK, 10_004, 15)
hp.on_depth(t + 2_000_000, ASK, 10_002, 0)
print(hp.on_depth(t + 2_000_000, ASK, 10_001, 0)) # the ask jumps to 10_004: both quotes replaced
print(hp.on_fill(t + 3_000_000, BID, 3, 9_999, 2), "inventory", hp.inventory)
print(hp.on_timer(t + 3_100_000))
print(hp.signals())
```

```text
native
[]
[(1, 1, 1, 0, 9998, 2), (1, -1, 2, 0, 10002, 2)]
[]
[(3, 1, 3, 1, 9999, 2), (3, -1, 4, 2, 10003, 2)]
[(1, 1, 5, 0, 9999, 2)] inventory 2
[]
(9, 1800000, 0, 10001222220)
```

`make_hotpath(config, backend="auto")` picks the native core when it is built and not disabled
(`VIETQUANT_NATIVE=0`), the Python reference otherwise; `"python"` and `"native"` force one
(`"native"` raises `ImportError` with the build command when it is missing).

## Intents

An intent is the tuple `(kind, side, cid, old_cid, price, qty)`; `hotpath.Intent` names the
fields.

| kind | value | meaning |
|---|---|---|
| `PLACE` | 1 | new order `cid` at `price`, `qty` lots |
| `CANCEL` | 2 | cancel the live order `cid` (`price`, `qty` are those of the order) |
| `REPLACE` | 3 | cancel `old_cid` and place `cid` on the same side at `price`, `qty` |

`side` is `BID = 1` or `ASK = -1`. Client ids are issued in order from `first_cid`, one per
place or replace. The core assumes an intent is applied; tell it otherwise with `on_closed`
(the venue rejected the order or confirmed a cancel), and tell it about executions with
`on_fill`. There is at most one live quote per side.

## Events

| call | meaning |
|---|---|
| `on_depth(now, side, price, qty)` | a price level is now `qty` lots (absolute, `0` deletes) |
| `on_clear(now, side=0)` | drop one side or both (snapshot restart, resync) |
| `on_trade(now, aggressor, price, qty)` | a print; `aggressor` is `1` for a buyer lifting asks |
| `on_fill(now, side, cid, price, qty)` | our order executed; updates inventory and the live quote |
| `on_closed(now, cid)` | the venue closed our order `cid` (rejected, cancelled, expired) |
| `on_timer(now)` | re-evaluate; releases quotes the throttles held back |
| `process(events)` | a batch of `vietquant.hft.events.Event` rows, in order |

Each returns the list of intents it produced. `now` is the strategy-side clock (`local_ts` of a
feed row); it never runs backwards inside the core (a smaller value is ignored). `process`
dispatches `DEPTH`, `SNAPSHOT`, `CLEAR` and `TRADE` rows, skips rows without a local timestamp
(`local_ts < 0`) and raises `ValueError` for any other kind (L3 rows are not handled here).
Invalid input (side not ±1, price outside `1..=2^40`, negative size, an out-of-range config) is
a `ValueError` in both backends. `process_packed(pack_events(events))` on the native core takes
a whole recorded tape as one `bytes` object (seven native-endian `int64` per event) and skips
the per-event Python object handling.

## Model

**Book.** Two sorted arrays per side (price, size), best level last, so updates near the top of
the book move a few elements. At most `max_levels` levels are kept per side (the farthest is
dropped beyond that). The book is *quotable* when both sides are non-empty and not crossed.

**Best-level order-flow imbalance** (Cont, Kukanov, Stoikov, *The price impact of order book
events*, 2014). When the top of the book `(bid, bid size, ask, ask size)` changes between two
states with both sides present,

$$e = \mathbb 1[P^b_n \ge P^b_{n-1}]\,q^b_n - \mathbb 1[P^b_n \le P^b_{n-1}]\,q^b_{n-1}
 + \mathbb 1[P^a_n \ge P^a_{n-1}]\,q^a_{n-1} - \mathbb 1[P^a_n \le P^a_{n-1}]\,q^a_n ,$$

and `ofi_ewma += (e·SCALE − ofi_ewma)·ofi_alpha // SCALE`. Updates deeper in the book do not
move it. `signals()` returns `(last e, ofi_ewma, flow_ewma, fair)`.

**Trade flow.** `flow_ewma` is the same EWMA of the signed trade size (`flow_alpha`).

**Micro-price from queue imbalance.** With $I = (q^b - q^a)/(q^b + q^a) \in [-1, 1]$ and spread
$s = P^a - P^b$ in ticks,

$$\text{fair} = \tfrac{P^a + P^b}{2} + s \sum_{k\ge1} c_k I^k
 + \text{ofi\_coef}\cdot\text{ofi\_ewma} + \text{flow\_coef}\cdot\text{flow\_ewma}.$$

`micro_coefs` holds $c_1 \dots c_n$ (1 to 8 values, scale `SCALE`). The default `(500_000,)` is
$c_1 = 1/2$: the size-weighted mid $(P^b q^a + P^a q^b)/(q^a+q^b)$. Fit coefficients with the
Markov-chain micro-price of `vietquant.optimal.microprice` or with a regression on your own tape
and pass the result in.

**Quote (GLFT form).** With inventory $q$ in lots, half-spread $h$ and skew $\kappa$ (both in
ticks, `half_spread` and `skew`; `skew` is per lot), as in `GLFTAsymptotic.depths` of
`vietquant.optimal.market_making` (bid depth $h + \kappa q$, ask depth $h - \kappa q$):

$$\text{bid} = \lfloor \text{fair} - (h + \kappa q) \rfloor,\qquad
  \text{ask} = \lceil \text{fair} + (h - \kappa q) \rceil ,$$

rounded away from the fair price, then capped to stay passive (`bid ≤ best ask − 1`,
`ask ≥ best bid + 1`; if they still meet, `ask = bid + 1`). The size is `order_lots`, reduced so
that a fill cannot take the inventory past `±max_inventory`; a side with no room is not quoted
(its live order is cancelled). A book that is empty on one side or crossed pulls both quotes.
`glft_config(tick_size=…, lot_size=…, a=…, k=…, gamma=…, sigma=…)` fills `half_spread` and
`skew` from `vietquant.optimal.glft_asymptotic` (price units to ticks and lots, rounded to the
fixed-point grid); it imports `vietquant.optimal` only when called.

**Throttles.** Per side, a live quote is replaced only when the target moved by at least
`min_price_change` ticks, or when it is larger than the size now allowed. Every place or replace
must also satisfy

* `min_requote_ns`: at least this long since the last action on that side;
* `max_orders_per_sec`: fewer than this many actions (place, replace *or* cancel) in the last
  second, over both sides.

A held-back quote is retried on the next event of any kind and on `on_timer`. **Cancels are
never held back** (pulling a quote is a risk action) but they count towards the rate window.

Parameters and defaults (`HotPathConfig`, all integers):

| field | default | meaning |
|---|---|---|
| `micro_coefs` | `(500_000,)` | micro-price polynomial in the imbalance, `SCALE` units |
| `ofi_alpha`, `flow_alpha` | 200 000, 100 000 | EWMA weights in `1..=SCALE` |
| `ofi_coef`, `flow_coef` | 0, 0 | ticks per lot of smoothed OFI / trade flow added to fair, `SCALE` units |
| `half_spread` | 1 500 000 | $h$ in ticks × `SCALE` |
| `skew` | 20 000 | $\kappa$ in ticks per lot × `SCALE` |
| `order_lots`, `max_inventory` | 1, 10 | quote size and inventory bound, lots |
| `min_requote_ns`, `max_orders_per_sec`, `min_price_change` | 1 000 000, 20, 1 | throttles |
| `first_cid`, `max_levels` | 1, 256 | first client id, levels kept per side |

Validity ranges are checked by `HotPathConfig.validate()` (the Rust constructor applies the same
rules). Prices and sizes up to $2^{40}$ are accepted, fixed-point parameters up to $2^{50}$;
intermediates are `i128` in Rust and unbounded in Python, so the two cannot overflow differently.

## Python and Rust give the same intents

```python
from vietquant.hft.data import synthetic_events
from vietquant.hft.hotpath import HotPathConfig, PyHotPath, NativeHotPath, pack_events, glft_config

asset, events = synthetic_events(seed=7, duration_s=120, snapshot_interval_ms=5)
cfg = glft_config(tick_size=float(asset.tick_size), lot_size=float(asset.lot_size),
                  a=5.0, k=50.0, gamma=0.1, sigma=0.01, base=HotPathConfig(order_lots=3, max_inventory=12))
print(cfg.half_spread, cfg.skew)
py = PyHotPath(cfg).process(events)
nat = NativeHotPath(cfg)
rs = nat.process(events)
print(len(events), len(py), py == rs)
print(py[:3])
rs2 = NativeHotPath(cfg).process_packed(pack_events(events))
print(rs2 == py)
```

```text
2009667 23328
17450 1624 True
[(1, 1, 1, 0, 9998, 3), (1, -1, 2, 0, 10003, 3), (3, 1, 3, 1, 9999, 3)]
True
```

(`half_spread` 2.0097 ticks, `skew` 0.0233 ticks per lot.) `tests/test_hft_hotpath.py` does this
event by event for three configurations (default, heavily throttled, all signals on) and three
seeds, with simulated fills against our quotes, timers and rejects mixed in, and also checks the
batch and packed paths and that the sessions are not vacuous (quotes placed, replaced, filled,
throttled). It is skipped when the extension is not built; `VIETQUANT_REQUIRE_NATIVE=1` turns the
skip into a failure.

## Build the native core

```bash
export UV_CACHE_DIR=$HOME/.cache/vq-uv
uv run --no-sync maturin develop --release -m rust/vietquant-core/Cargo.toml   # install
cd rust/vietquant-core
cargo test                                                    # pure-Rust core, no Python
cargo fmt --check
cargo clippy --all-targets --features python -- -D warnings
```

`vietquant._native.hotpath_available()` reports whether the installed extension has
`NativeHotPath`. The pure core is `rust/vietquant-core/src/quote.rs`; the PyO3 binding is
`src/quote_py.rs` behind the existing `python` feature. A warm core allocates nothing per event:
the book arrays and the throttle ring are sized at construction, and intents are appended to a
caller-owned vector (the Python binding builds one list of tuples per call, which is the
unavoidable Python cost).

## Diagnostics

Both backends' `process` is wrapped in `vietquant.diagnostics` instrumentation, off by default
and nearly free when off:

* timing `(vietquant.hft.hotpath, batch)`: one sample per `process` call (its exceptions count as
  errors);
* counters `events` and `intents`; gauge `python_intents_per_batch` / `native_intents_per_batch`.

```python
from vietquant import diagnostics as diag
diag.enable()
PyHotPath(cfg).process(events)
NativeHotPath(cfg).process(events)
print(diag.report())
```

```text
layers (by total time)
layer    calls  errors  time      share 
engines  2      0       16.87 ms  100.0%

components (top 20 by total time)
layer    component              operation  calls  errors  total     mean     p50<=    p99<=     max     
engines  vietquant.hft.hotpath  batch      2      0       16.87 ms  8.44 ms  1.05 ms   15.83 ms  15.83 ms

counters
layer    component              metric   value
engines  vietquant.hft.hotpath  events   34900
engines  vietquant.hft.hotpath  intents  3248 

gauges
layer    component              metric                    last  min   max   samples
engines  vietquant.hft.hotpath  native_intents_per_batch  1624  1624  1624  1      
engines  vietquant.hft.hotpath  python_intents_per_batch  1624  1624  1624  1      
```

The per-event calls (`on_depth`, `on_trade`, …) are not probed: a probe costs more than the
native call itself. Time them from your shell with `diag.observe`, or use the batch path.

## Benchmark

```bash
uv run --no-sync python tools/bench_hotpath.py --rust        # default: 600 s tape, 5 repeats
```

One seeded tape (`synthetic_events(seed=1, duration_s=600, snapshot_interval_ms=1)`), the same
configuration (`HotPathConfig(order_lots=3, max_inventory=12)`) and no fills. *events/s* is the
best of 5 whole-tape runs; *p50/p99/max* are single `on_depth` / `on_trade` calls timed with
`perf_counter_ns` around each call. Apple M4 (arm64, macOS), Python 3.11.15, Rust 1.89, release
profile (`lto = "fat"`):

```text
arm64 Darwin 3.11.15, 88064 events (600 s tape, seed 1)
timer overhead per measured call: p50 41 ns (not subtracted)
backend                      events/s   p50 ns   p99 ns     max ns  intents
python                      1,031,508      542     2041       9584     8992
native                     14,735,046       83      250       9041     8992
native (packed tape)       25,391,480                                  8992
rust (no Python call)      20,081,101       42      125       1000     8992
```

* The four rows produce the same 8 992 intents. `native` is `process(list of Event)` for
  throughput and a per-event call into the extension for latency (it includes the Python-to-Rust
  call); `native (packed tape)` is `process_packed`; `rust (no Python call)` is the
  `hotpath_bench` example (`cargo run --release --example hotpath_bench`), which reads the same
  tape and times `QuoteCore::on_event` inside Rust.
* The clock ticks in 41.7 ns steps on this machine (the timer overhead row), so percentiles are
  multiples of it: the Rust p50 of 42 ns is one tick, i.e. *at most a few tens of nanoseconds
  per event*; the whole-tape rate says 20 M events/s ≈ 50 ns per event on average. A 1 800 s tape
  run once before this one gave 31 M events/s for the Rust row and 12 M / 24 M for the native
  rows, so expect large run-to-run variation on this laptop (the Rust row moved from 20 M to
  31 M); the native-over-Python ratio was 12–14× in throughput and about 7× in per-call p50
  latency both times.
* The Python p99 (2 µs) and the maxima are dominated by the interpreter and OS jitter, not by
  the model.
* The tape is sparse (about 150 events/s of simulated time): these are costs per event, not
  claims about a live feed. The numbers are for this machine only.

## Building with blaze (not run here)

The owner wants builds with [blaze](https://github.com/indexable-inc/blaze) ("Incremental rust
builds up to 92x faster than cargo/rustc", a drop-in for `cargo build/run/test/check`). **It was
not run for this work:** the release installed at `~/.blaze/bin/blaze` dies with `SIGILL` (exit
status 132) on this Apple M4, even for `blaze --version`. The release binaries use the FEAT_CSSC
instructions (`umin`), and `sysctl hw.optional.arm.FEAT_CSSC` is `0` on this CPU. This is a
property of the prebuilt blaze, not of the crate, and nothing was done to work around it; every
build and test in this guide used cargo and maturin.

The crate was kept compatible with blaze's drop-in claim: plain stable Rust (`edition = "2021"`,
`rust-version = "1.82"`), no `build.rs` in `vietquant-core` (PyO3's own build script runs in
blaze's build-script sandbox), no nightly features, no proc-macro of its own and no extra
dependency for the hot path (`quote.rs` uses `std` only).

On a supported machine (the README lists macOS Apple Silicon, Linux ARM64 and Linux x86-64 as
supported; the release installed here needs an Apple CPU that has FEAT_CSSC, which the README
does not mention and the M4 lacks), per the blaze README and its cargo guide:

```bash
curl -fsSL https://ix.dev/blaze | sh                  # install (README)
cd rust/vietquant-core
blaze check                                           # typecheck and lint, incremental
blaze test                                            # pure-Rust tests (quote.rs unit tests)
blaze build --release                                 # cached native build
blaze run --release --example hotpath_bench -- /path/tape.bin   # the Rust-only benchmark
blaze build --release --features python               # the PyO3 extension as a cdylib
```

`blaze {build,run,test,check}` take cargo's flags. The cargo guide of the 2026-10-27 release
(`docs/cargo.md`) says a `cdylib` is linked at cargo's path (`target/release/libvietquant_core.dylib`)
exporting the `#[no_mangle]` symbols; PyO3's `PyInit_vietquant_core` entry point should be one of
them [inference]. maturin is
not involved in that route, so to use the result copy the library into the environment as
`vietquant_core.abi3.so` next to `vietquant`. Each of these blaze commands and that copy step is
**unverified** here, as is whether blaze runs PyO3's build script (it needs a Python interpreter,
`PYO3_PYTHON`) in its sandbox. `cargo fmt --check` and `cargo clippy` stay cargo's; blaze's own
`check` is a different linter. When you try it, compare `blaze test` against `cargo test` and run
`tests/test_hft_hotpath.py` against the library it produced.

Sources read for this section (2026-12-08): the blaze README
(<https://github.com/indexable-inc/blaze>), the site (<https://ix.dev/blaze/>), the cargo guide
at tag `v0.20261027.0` (<https://github.com/indexable-inc/blaze/blob/v0.20261027.0/docs/cargo.md>)
and the cdylib issue (<https://github.com/indexable-inc/blaze/issues/262>). The cargo guide is
from the `ra-jit` era of the project and the README on `main` is newer; command names and
flags may have moved since.

## Limits

* One instrument per object; one live quote per side; fixed `order_lots` (no ladders).
* L2 only: market-by-order rows are rejected. A venue book that needs sequence checking
  (Binance `U`/`u`, Hyperliquid snapshots) must be synchronised before the events get here:
  call `on_clear` and replay the snapshot after a gap.
* The micro-price coefficients and the EWMA weights are inputs; nothing here fits them. The
  OFI and trade-flow terms are zero by default (`ofi_coef = flow_coef = 0`).
* The core assumes an intent takes effect at once (no in-flight state, no ack latency); a
  shell that sees rejects must call `on_closed`. Fees, funding, the venue's price and size
  filters and notional limits belong to the broker (`vietquant.adapters`), not to this core.
* Prices and sizes are limited to $2^{40}$, `max_orders_per_sec` to $2^{20}$ (it sizes the
  throttle ring).
* Event-time EWMAs: the weight does not depend on the time between events.
