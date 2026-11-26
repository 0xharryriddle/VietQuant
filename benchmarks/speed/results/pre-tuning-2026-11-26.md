# VietQuant speed comparison, 2026-11-26

Apple M4, 10 cores, macOS-26.5.1-arm64-arm-64bit, Python 3.11.15. Load average at start 3.8, 6.8, 5.4.

Versions: vietquant 0.0.0.dev0, numpy 2.5.5, backtrader 1.9.78.123, backtesting 0.6.6, nautilus_trader 1.231.0, vectorbt 1.2.1, pandas 3.1.1.

Wall time covers the run only (data loading and conversion are in the JSON). Best of the first 3 timed runs and median of 5, after one warm-up. `x VietQuant` is the row's best time divided by VietQuant's: above 1 the row is slower than VietQuant, below 1 faster.

| workload | framework | bars | best of 3 (s) | median of 5 (s) | bars/s (best) | x VietQuant | entries / exits | final equity | cross-check |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| event_1x10000 | VietQuant | 10,000 | 0.0639 | 0.0643 | 156,428 | 1.00 | 143 / 142 | 99,981,522 | trades match; equity diff +0.00 |
| event_1x10000 | VietQuant (built-in SmaCrossover) | 10,000 | 0.0641 | 0.0655 | 156,015 | 1.00 | 143 / 142 | 131,189,668 | excluded: different position sizing |
| event_50x2520 | VietQuant | 126,000 | 0.5527 | 0.5528 | 227,992 | 1.00 | 1699 / 1685 | 100,124,089 | trades match; equity diff +0.00 |
| event_50x2520 | VietQuant (built-in SmaCrossover) | 126,000 | 0.5996 | 0.6014 | 210,141 | 1.08 | 1698 / 1684 | 133,013,748 | excluded: different position sizing |
| sweep_120x5000 | VietQuant | 600,000 | 0.0522 | 0.0529 | 11,488,989 | 1.00 | n/a | per pair in JSON | reference |
| event_1x10000 | backtrader | 10,000 | 0.2623 | 0.2765 | 38,118 | 4.10 | 143 / 142 | 99,981,522 | trades match; equity diff +0.00 |
| event_1x10000 | backtesting.py | 10,000 | 0.0456 | 0.0456 | 219,474 | 0.71 | 143 / 142 | 99,981,522 | trades match; equity diff +0.00 |
| event_1x10000 | NautilusTrader | 10,000 | 0.5232 | 0.5535 | 19,115 | 8.18 | 143 / 142 | 99,981,522 | trades match; equity diff +0.00 |
| event_50x2520 | backtrader | 126,000 | 2.8485 | 2.8591 | 44,233 | 5.15 | 1699 / 1685 | 100,124,089 | trades match; equity diff +0.00 |
| event_50x2520 | backtesting.py | 126,000 | 0.4812 | 0.6059 | 261,871 | 0.87 | 1699 / 1685 | 100,124,089 | trades match; equity diff +0.00 |
| event_50x2520 | NautilusTrader | 126,000 | 3.9189 | 3.9412 | 32,152 | 7.09 | 1699 / 1685 | 100,124,089 | trades match; equity diff +0.00 |
| sweep_120x5000 | vectorbt | 600,000 | 0.0226 | 0.0233 | 26,553,568 | 0.43 | n/a | per pair in JSON | entry counts equal on 120/120 pairs; final equity rel diff median 5.1e-03, max 3.0e-02; each matches a float64 reference of its own sizing rule to 0e+00 / 1e-15 |

Variants:

- event_1x10000 / VietQuant: run_backtest, custom fixed-size SMA strategy (matches the others)
- event_1x10000 / VietQuant (built-in SmaCrossover): run_backtest, built-in SmaCrossover: 95% of equity sizing, timing only
- event_50x2520 / VietQuant: run_backtest, custom fixed-size SMA strategy (matches the others)
- event_50x2520 / VietQuant (built-in SmaCrossover): run_backtest, built-in SmaCrossover: 95% of equity sizing, timing only
- sweep_120x5000 / VietQuant: vietquant.fast.sweep, signal sma_crossover, gross=1.0
- event_1x10000 / backtrader: Cerebro, default broker (market orders fill at the next open), preloaded feeds; feed objects are built inside the timed run
- event_1x10000 / backtesting.py: Backtest.run, trade_on_close=False (fills at next open)
- event_1x10000 / NautilusTrader: BacktestEngine, bars drive the strategy, one open quote per bar drives fills (market orders fill at the next bar's open via a 2 h order latency), logging bypassed; engine construction is inside the timed run
- event_50x2520 / backtrader: Cerebro, default broker (market orders fill at the next open), preloaded feeds; feed objects are built inside the timed run
- event_50x2520 / backtesting.py: Backtest.run, trade_on_close=False (fills at next open); 50 independent single-asset runs, PnL summed (no multi-asset mode)
- event_50x2520 / NautilusTrader: BacktestEngine, bars drive the strategy, one open quote per bar drives fills (market orders fill at the next bar's open via a 2 h order latency), logging bypassed; engine construction is inside the timed run
- sweep_120x5000 / vectorbt: MA.run over 120 (fast, slow) pairs + Portfolio.from_signals (all-in, fills at next open)
