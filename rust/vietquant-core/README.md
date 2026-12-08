# vietquant-core

Optional Rust core for VietQuant: an L3 price-time order book on integer ticks/lots and the
call-auction `uncross`, with PyO3 bindings (module `vietquant_core`). It mirrors
`vietquant.market.book.OrderBook` (integer API, phases, price band, ATO/ATC) and
`vietquant.market.auction` exactly; the pure-Python code stays the reference and fallback.

```bash
cargo test                                          # pure Rust core, no Python needed
maturin develop --release -m rust/vietquant-core/Cargo.toml   # install into the active venv
maturin build --release -o <dir>                    # or build a wheel
pytest tests/test_native.py                         # parity tests (skip if not built)
python tools/bench/native_bench.py                  # Python vs native
```

Python API: `NativeBook` (`submit`, `cancel`, `modify`, `apply_batch`, `depth`, `best_bid`,
`best_ask`, `order`, `set_phase`, `set_price_band`, `indicative`, `uncross`), module functions
`uncross` and `indicative`. Prices and quantities are `i64`; use `vietquant._native` for the
lazy loader (`VIETQUANT_NATIVE=0` disables) and backend-neutral helpers.

`NativeHotPath` (`src/quote.rs`, bound in `src/quote_py.rs`) is the sans-IO quoting hot path
(L2 book, best-level OFI, micro-price, GLFT-style quotes, order throttles) behind
`vietquant.hft.hotpath`; `cargo run --release --example hotpath_bench -- TAPE key=value ...` times
it without Python (see `docs/hot-path.md` and `tools/bench_hotpath.py`).
