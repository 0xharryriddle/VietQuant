# Visualization

VietQuant draws charts in three ways. Each one works offline and needs no plotting library. The [visual tour](../README.md#visual-tour) shows panels from every dashboard kind.

| Output | Best for | How |
|---|---|---|
| Interactive dashboard | Exploring a run: zoom, pan, synced cursors, 3D | `vq.write_dashboard(run.payload, "x.html")`, CLI `--html`, the app, or displaying `run` in a notebook |
| Tearsheet | Printing, email, PDF | `run.tearsheet()` → standalone HTML with inline SVG and no JavaScript |
| SVG charts | Reports, notebooks, R Markdown | `vietquant.viz.svg.line_chart(...)` and friends |

## Dashboards

**Backtest** dashboards show:

- KPIs, equity against the benchmark, an underwater curve and the five worst drawdowns.
- Annual and monthly returns, rolling Sharpe, volatility, beta and correlation.
- Allocation over time, per-symbol P&L contribution, turnover and cumulative fees.
- Trade analysis (return against holding period), the return distribution with a QQ plot, and return correlations.
- A sweep heatmap with a 3D surface when the config has a `sweep`.
- Factor IC, IC decay and quantile returns when it has an `analysis.factor`.

**Order-book** dashboards show:

- A 3D book, a price ladder and cumulative depth.
- A liquidity heatmap, spread and imbalance series, and a spread histogram.
- A volume profile and a trade tape.
- The maker's inventory and P&L, split into spread capture and inventory P&L. This split is approximate at snapshot resolution.

**Dataset** dashboards (`vietquant data inspect FILE --html`, `vq.dataset_payload(report, data, title=...)`, or **Data → Inspect** in the app) show the quality score, coverage by symbol and month, issues by kind, prices with issue markers, the return distribution and correlations.

**Regime** dashboards (`vietquant regime study CONFIG --html`, or **Regimes** in the app) show prices with causal regime bands, HMM state probabilities and transitions, ACF of returns and of |returns|, indicator correlations, spell durations and whipsaw, per-regime performance, the four uses of a regime (filter, sizing, adaptation, allocation), R-multiples by indicator bin, MAE/MFE, data snooping, the threshold curve, walk-forward folds, the random-filter benchmark, the holdout, and a look-ahead comparison marked `LOOK-AHEAD`. See the [regimes guide](regimes.md).

**RL** dashboards (`vietquant rl run CONFIG --html`, or **RL** in the app) show the environment's observation and action spaces, the learning curve with periodic validation, mean test return per policy with confidence intervals, per-episode test returns, one test episode replayed for the agent and every baseline, the action distribution, and the paired comparison table. See the [RL guide](rl.md).

Every dashboard is a single HTML file with its data embedded, so you can share one as an attachment.

## Notebooks

In Jupyter, VS Code and Colab, the last expression of a cell renders the full dashboard when it is one of these:

- a `BacktestRun`, returned by `vq.run_backtest_config`;
- a `BookRun`, returned by `vq.simulate_book(config)`;
- `vq.show(payload)`.

The dashboard runs inside a sandboxed `<iframe srcdoc>`, so the notebook does not need to be trusted.

## SVG charts

```python
from vietquant.viz import svg

eq = run.tables()["equity"]
chart = svg.line_chart({"equity": eq["equity"]}, eq["ts"], title="Equity", y_format="{:,.0f}")
chart.save("equity.svg")       # notebooks show it automatically
```

`line_chart`, `area_chart`, `bar_chart`, `histogram`, `heatmap` and `scatter` take plain sequences and return an `SvgChart`. They accept `theme="light"` (the default) or `"dark"`. Output is deterministic, so a regenerated report diffs cleanly.
