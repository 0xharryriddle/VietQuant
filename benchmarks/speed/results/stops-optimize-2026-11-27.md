| objective | framework | trials | best of 3 (s) | ms/trial | objective (s) | sampler overhead (ms/trial) |
|---|---|---:|---:|---:|---:|---:|
| analytic | VietQuant optimize (tpe) | 200 | 0.248 | 1.24 | 0.000 | 1.24 |
| analytic | Optuna TPESampler | 200 | 0.242 | 1.21 | 0.000 | 1.21 |
| backtest | VietQuant optimize (tpe) | 100 | 2.401 | 24.01 | 2.333 | 0.68 |
| backtest | Optuna TPESampler | 100 | 2.676 | 26.76 | 2.562 | 1.14 |
