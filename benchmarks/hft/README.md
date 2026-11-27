# HFT backtester benchmark

Throughput of `vietquant.hft` on seeded synthetic tapes, optionally next to hftbacktest on the same
tape and strategy.

```bash
uv run --locked --no-sync python benchmarks/hft/bench.py                     # vietquant only
uv run --no-sync --with hftbacktest python benchmarks/hft/bench.py           # adds hftbacktest rows
```

Options: `--seed` (1), `--duration-s` (120), `--repeat` (3, best time is reported), `--step-ms` (10,
how often the strategy runs), `--l3-ops` (200000).

Scenarios: a 680k-event L2 tape from the Hawkes flow generator (`limit_rate=400`, `market_rate=200`,
1 ms snapshots); the feed alone; a requoting market maker (post at the touch, replace when it
moves, +-3 lots, 1 ms entry and response latency) with `RiskAverseQueue` + `NoPartialFill` and with
`ProbQueue.power(2)` + `PartialFill`; an L3 feed replay; `accel.precompute_fills` and
`accel.sweep_market_maker`. The same strategy runs in hftbacktest (`HashMapMarketDepthBacktest`)
and fills the same number of orders (1441 / 1643), which also serves as a sanity check.

Reading the numbers: "tape events/s" is tape length divided by wall time. The hftbacktest
strategy rows are driven from Python, one call per step, exactly like the VietQuant ones; its
core is compiled Rust, ours is pure Python, so expect it to be much faster. For the partial-fill
scenario hftbacktest orders are 1e-9 lots smaller to dodge its `InvalidOrderStatus` error on an
exact-size fill (see `docs/hft.md`). Timings vary by a few tens of percent between runs on a laptop.
