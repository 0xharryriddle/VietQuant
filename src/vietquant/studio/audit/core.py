"""``audit``: the fact sheet of a strategy review."""

from __future__ import annotations

import math
import statistics
from datetime import date
from pathlib import Path
from typing import Any

from vietquant.analytics import (
    drawdown_series,
)
from vietquant.markets.base import FeeSchedule
from vietquant.markets.vn import EQUITY_FEES
from vietquant.studio.audit.engine import (
    _DAILY_PPY,
    _RULES,
    BOOT_DRAWS,
    CONFIDENCE,
    COST_MULTIPLES,
    _by_year,
    _daily_series,
    _gross,
    _index_closes,
    _index_returns,
    _infer_ppy,
    _inference,
    _is_daily,
    _lagged,
    _Market,
    _net,
    _performance,
    _regime_labels,
    _rule_checks,
    _sessions_between,
    _trade_list,
    _trade_series,
)
from vietquant.studio.audit.load import load_returns, load_trades
from vietquant.studio.facts import FactSheet
from vietquant.studio.panel import MarketDataset
from vietquant.tables import Table


def _label(key: str) -> tuple[str, str]:
    return _LABELS.get(key, (key, key))


_LABELS: dict[str, tuple[str, str]] = {
    "total_return": ("Tổng lợi suất", "Total return"),
    "ann_return": ("Lợi suất quy năm", "Annualised return"),
    "ann_vol": ("Biến động quy năm", "Annualised volatility"),
    "sharpe": ("Sharpe", "Sharpe ratio"),
    "sortino": ("Sortino", "Sortino ratio"),
    "max_dd": ("Sụt giảm tối đa", "Maximum drawdown"),
    "max_dd_obs": ("Thời gian sụt giảm dài nhất (quan sát)", "Longest drawdown (observations)"),
    "calmar": ("Calmar", "Calmar ratio"),
    "skew": ("Độ lệch", "Skewness"),
    "kurtosis": ("Độ nhọn", "Kurtosis"),
    "n_obs": ("Số quan sát", "Observations"),
    "n_trades": ("Số giao dịch", "Trades"),
    "hit_rate": ("Tỷ lệ thắng", "Hit rate"),
    "payoff": ("Tỷ lệ lãi/lỗ trung bình", "Payoff ratio"),
    "profit_factor": ("Hệ số lợi nhuận", "Profit factor"),
    "expectancy": ("Kỳ vọng mỗi giao dịch (ròng)", "Expectancy per trade (net)"),
    "avg_hold": ("Số phiên nắm giữ trung bình", "Average holding (sessions)"),
    "psr": ("PSR (Sharpe dương)", "PSR (positive Sharpe)"),
    "dsr": ("DSR (đã hiệu chỉnh số lần thử)", "DSR (adjusted for trials)"),
    "boot_lo": ("Cận dưới Sharpe (bootstrap)", "Sharpe lower bound (bootstrap)"),
    "boot_hi": ("Cận trên Sharpe (bootstrap)", "Sharpe upper bound (bootstrap)"),
    "min_trl_years": ("Thời gian theo dõi tối thiểu (năm)", "Minimum track record (years)"),
}


def audit(
    *,
    trades: Table | str | Path | None = None,
    returns: Table | str | Path | None = None,
    dataset: MarketDataset | None = None,
    n_trials: int = 1,
    sr_variance: float | None = None,
    fees: FeeSchedule = EQUITY_FEES,
    seed: int = 0,
) -> FactSheet:
    """Audit a trade log and/or a return series; returns a fact sheet of kind ``"audit"``.

    ``n_trials`` is the number of strategy variants tried before this one was chosen (DSR).
    ``sr_variance`` is the variance, across those variants, of their per-period (not annualised)
    Sharpe ratios; without it the DSR uses this series' own Sharpe sampling variance, an
    approximation the report labels (fact ``dsr_basis``).
    ``dataset`` enables the equal-weight daily series, the regime split, the benchmark and the
    Vietnam rule checks.  See the module docstring for how each input is used.
    """
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    if sr_variance is not None and not (math.isfinite(sr_variance) and sr_variance >= 0.0):
        raise ValueError("sr_variance must be a non-negative finite number")
    if trades is None and returns is None:
        raise ValueError("audit needs trades and/or returns")
    trade_table = load_trades(trades) if trades is not None else None
    return_table = load_returns(returns) if returns is not None else None
    tlist = _trade_list(trade_table) if trade_table is not None else []
    market = _Market.build(dataset) if dataset is not None else None
    notes: list[str] = []

    bench: dict[date, float] = {}
    bench_name = ""
    if return_table is not None:
        basis = "returns"
        days = list(return_table["date"])
        rets = [float(r) for r in return_table["return"]]  # type: ignore[arg-type]
        ppy = _infer_ppy(days)  # type: ignore[arg-type]
        if "benchmark" in return_table:
            bench = {
                d: float(b)  # type: ignore[arg-type]
                for d, b in zip(days, return_table["benchmark"], strict=True)
                if b is not None
            }
            bench_name = "benchmark"
    elif market is not None:
        basis = "daily"
        days, rets = _daily_series(tlist, market, fees, 1.0)
        if len(rets) < 2:
            raise ValueError("trades do not overlap the dataset dates; cannot build a series")
        ppy = float(_DAILY_PPY)
        notes.append(
            "Daily series: equal-weight over open positions, zero return when flat, "
            "fees charged on entry and exit days."
        )
    else:
        basis = "trade"
        days, rets = _trade_series(tlist, fees, 1.0)
        span = (max(t.exit for t in tlist) - min(t.entry for t in tlist)).days / 365.25
        ppy = len(rets) / span if span > 0 else float(len(rets))
        notes.append(
            "No dataset: Sharpe-type statistics use per-trade net returns annualised by trade "
            "frequency; the equity curve compounds trades in exit order."
        )
    if len(rets) < 2:
        raise ValueError("need at least 2 return observations")
    if basis != "trade" and dataset is not None:
        name, closes = _index_closes(dataset)
        if not bench:
            bench, bench_name = _index_returns(closes, days), name  # type: ignore[arg-type]
            if basis == "returns":
                notes.append(
                    f"Benchmark: the {name} change on each date from the index session before it."
                    if _is_daily(days)  # type: ignore[arg-type]
                    else f"Benchmark: the {name} change over each period of the return series, "
                    "from the close on or before the previous date to the close on or before the "
                    "date. The first date and a date after a gap have none, so the two are "
                    "compared without them."
                )
    if trade_table is not None and return_table is not None:
        notes.append("Returns were supplied separately: cost sensitivity is skipped.")

    perf = _performance(rets, ppy)
    block = 1 if basis == "trade" else 5
    inference = _inference(rets, ppy, n_trials, block, seed, sr_variance)
    equity = [1.0]
    for r in rets:
        equity.append(equity[-1] * (1.0 + r))
    drawdowns = drawdown_series(equity[1:]) if equity[1] > 0 else [0.0] * len(rets)
    start = min(t.entry for t in tlist) if basis == "trade" else days[0]  # type: ignore[type-var]
    end = days[-1]  # type: ignore[index]
    years = (end - start).days / 365.25 if basis == "trade" else len(rets) / ppy
    # benchmark aligned to the series
    aligned = [(d, r, bench[d]) for d, r in zip(days, rets, strict=True) if d in bench]
    equity_rows = {
        "date": list(days),
        "equity": equity[1:],
        "drawdown": drawdowns,
        "benchmark": [None] * len(rets),
    }
    bench_perf: dict[str, float | int | None] = {}
    same_perf: dict[str, float | int | None] = {}  # the strategy over the benchmark's dates
    bench_corr = None
    if len(aligned) >= 30 and basis != "trade":
        b_rets = [b for _, _, b in aligned]
        bench_perf = _performance(b_rets, ppy)
        s_rets = [r for _, r, _ in aligned]
        if statistics.pstdev(b_rets) > 0 and statistics.pstdev(s_rets) > 0:
            bench_corr = statistics.correlation(s_rets, b_rets)
        same_perf = _performance(s_rets, ppy)
        level = equity[list(days).index(aligned[0][0])]  # both curves start from one level
        by_day = {}
        for d, _, b in aligned:
            level *= 1.0 + b
            by_day[d] = level
        equity_rows["benchmark"] = [by_day.get(d) for d in days]

    sheet = FactSheet(
        "audit",
        end,  # type: ignore[arg-type]
        "Báo cáo đánh giá độc lập chiến lược định lượng",
        "Independent strategy review: quantitative statistical report",
    )

    def add(
        key: str, value: Any, kind: str, decimals: int = 2, labels: tuple[str, str] | None = None
    ) -> None:
        vi, en = labels if labels else _label(key)
        sheet.add(key, value, kind, label_vi=vi, label_en=en, decimals=decimals)

    # scope
    add("basis", basis, "text")
    synthetic = dataset is not None and dataset.meta.get("source") == "synthetic"
    add("synthetic", "yes" if synthetic else "no", "text")
    if synthetic:
        sheet.title_vi += " (dữ liệu mô phỏng)"
        sheet.title_en += " (synthetic data)"
    add("n_obs", len(rets), "int")
    add("period_start", start, "date")
    add("period_end", end, "date")
    add("years", years, "number", 1, ("Độ dài mẫu (năm)", "Sample length (years)"))
    add(
        "periods_per_year",
        ppy,
        "number",
        0 if basis != "trade" else 1,
        ("Số kỳ mỗi năm", "Periods per year"),
    )
    add("n_trials", n_trials, "int", labels=("Số lần thử khai báo", "Declared trials"))
    add(
        "dsr_basis",
        "supplied" if sr_variance is not None else "approximation",
        "text",
        labels=(
            "Phương sai Sharpe giữa các lần thử (DSR)",
            "Cross-trial Sharpe variance (DSR)",
        ),
    )
    add("conf", CONFIDENCE, "pct", 0, ("Mức tin cậy", "Confidence level"))
    add("boot_draws", BOOT_DRAWS, "int", labels=("Số lần bootstrap", "Bootstrap draws"))
    add("boot_block", block, "int", labels=("Độ dài khối trung bình", "Mean block length"))
    add(
        "fee_commission_bps",
        float(fees.commission_bps),
        "number",
        0,
        ("Phí môi giới (bps/chiều)", "Commission (bps per side)"),
    )
    add("fee_tax_bps", float(fees.sell_tax_bps), "number", 0, ("Thuế bán (bps)", "Sale tax (bps)"))
    # performance
    for key in ("total_return", "ann_return", "ann_vol"):
        add(key, perf[key], "pct")
    for key in ("sharpe", "sortino", "calmar", "skew", "kurtosis"):
        add(key, perf[key], "ratio")
    add("max_dd", perf["max_dd"], "pct")
    add("max_dd_obs", perf["max_dd_obs"], "int")
    add("bench_name", bench_name or None, "text", labels=("Benchmark", "Benchmark"))
    for key in ("total_return", "ann_return", "ann_vol", "max_dd"):
        add(f"bench_{key}", bench_perf.get(key), "pct", labels=_label(key))
    add("bench_sharpe", bench_perf.get("sharpe"), "ratio", labels=_label("sharpe"))
    if bench_perf:
        add("cmp_n", len(aligned), "int", labels=("Số kỳ so sánh", "Periods compared"))
        for key in ("total_return", "ann_return", "ann_vol", "max_dd"):
            add(f"cmp_{key}", same_perf.get(key), "pct", labels=_label(key))
        add("cmp_sharpe", same_perf.get("sharpe"), "ratio", labels=_label("sharpe"))
    add(
        "bench_corr",
        bench_corr,
        "ratio",
        labels=("Tương quan với benchmark", "Correlation with benchmark"),
    )
    # significance
    add("psr", inference["psr"], "pct")
    add("dsr", inference["dsr"], "pct")
    add("boot_lo", inference["boot_lo"], "ratio")
    add("boot_hi", inference["boot_hi"], "ratio")
    add(
        "min_trl_obs",
        inference["min_trl_obs"],
        "int",
        labels=("Số quan sát tối thiểu", "Minimum observations"),
    )
    add("min_trl_years", inference["min_trl_years"], "number", 1)

    # trade statistics
    nets = [_net(t, fees, 1.0) for t in tlist]
    grosses = [_gross(t) for t in tlist]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x <= 0]
    avg_win = statistics.fmean(wins) if wins else None
    avg_loss = statistics.fmean(losses) if losses else None
    loss_sum = -math.fsum(losses)
    hold: float | None = None
    if tlist:
        if market is not None:
            hold = statistics.fmean(_sessions_between(t.entry, t.exit, market) for t in tlist)
        else:
            from vietquant.markets.vn import hose as _hose

            calendar = _hose().calendar
            counts = []
            for t in tlist:
                counts.append(
                    sum(
                        calendar.is_trading_day(date.fromordinal(o))
                        for o in range(t.entry.toordinal() + 1, t.exit.toordinal() + 1)
                    )
                )
            hold = statistics.fmean(counts)
    have_trades = bool(tlist)
    add("n_trades", len(tlist) if have_trades else None, "int")
    add("hit_rate", len(wins) / len(nets) if have_trades else None, "pct")
    add("avg_win", avg_win, "pct", labels=("Lãi trung bình", "Average win"))
    add("avg_loss", avg_loss, "pct", labels=("Lỗ trung bình", "Average loss"))
    add(
        "payoff",
        avg_win / abs(avg_loss) if avg_win is not None and avg_loss else None,
        "ratio",
    )
    add(
        "profit_factor",
        math.fsum(wins) / loss_sum if have_trades and loss_sum > 0 else None,
        "ratio",
    )
    add("expectancy", statistics.fmean(nets) if have_trades else None, "pct")
    add("avg_hold", hold, "number", 1)

    # robustness: by year
    years_rows = _by_year(days, rets, ppy, 5 if basis == "trade" else 20)  # type: ignore[arg-type]
    add("n_years", len(years_rows), "int", labels=("Số năm đánh giá", "Years evaluated"))
    for k, row in enumerate(years_rows, 1):
        add(f"yr{k}_label", str(row["year"]), "text", labels=("Năm", "Year"))
        add(f"yr{k}_obs", row["obs"], "int", labels=("Số quan sát", "Observations"))
        add(f"yr{k}_sharpe", row["sharpe"], "ratio", labels=_label("sharpe"))
        add(f"yr{k}_return", row["total_return"], "pct", labels=_label("total_return"))
    negative = [r for r in years_rows if r["sharpe"] is not None and r["sharpe"] < 0]
    add(
        "n_neg_years",
        len(negative),
        "int",
        labels=("Số năm Sharpe âm", "Years with negative Sharpe"),
    )

    # robustness: regimes
    regime_rows: list[dict[str, Any]] = []
    regime_facts = {"calm": (None, None, None), "turbulent": (None, None, None)}
    if dataset is not None and basis != "trade":
        try:
            from vietquant.regimes.performance import regime_performance

            labels = _lagged(_regime_labels(closes, seed), days)  # type: ignore[arg-type]
            table = regime_performance(rets, labels, periods_per_year=int(round(ppy)))
            regime_rows = list(table.rows())
            for row in regime_rows:
                regime_facts[str(row["regime"])] = (row["share"], row["ann_return"], row["sharpe"])
        except ValueError as error:
            notes.append(f"Regime split skipped: {error}")
    for short, key in (("calm", "calm"), ("turb", "turbulent")):
        share, ann, sr = regime_facts[key]
        vi_name, en_name = ("yên tĩnh", "calm") if key == "calm" else ("biến động cao", "turbulent")
        add(
            f"reg_{short}_share",
            share,
            "pct",
            0,
            (f"Tỷ trọng pha {vi_name}", f"Share of {en_name} regime"),
        )
        add(
            f"reg_{short}_return",
            ann,
            "pct",
            labels=(f"Lợi suất pha {vi_name}", f"Return in {en_name} regime"),
        )
        add(
            f"reg_{short}_sharpe",
            sr,
            "ratio",
            labels=(f"Sharpe pha {vi_name}", f"Sharpe in {en_name} regime"),
        )

    # robustness: costs
    cost_rows: list[dict[str, Any]] = []
    if have_trades and basis in ("daily", "trade"):
        for mult in COST_MULTIPLES:
            if basis == "daily":
                _, series = _daily_series(tlist, market, fees, mult)  # type: ignore[arg-type]
            else:
                _, series = _trade_series(tlist, fees, mult)
            perf_m = _performance(series, ppy)
            cost_rows.append(
                {"multiple": mult, "sharpe": perf_m["sharpe"], "ann_return": perf_m["ann_return"]}
            )
    for k, mult in enumerate(COST_MULTIPLES):
        row = cost_rows[k] if cost_rows else {"sharpe": None, "ann_return": None}
        add(f"cost_mult_{mult}", mult, "int", labels=("Hệ số chi phí", "Cost multiple"))
        add(
            f"sharpe_cost_{mult}",
            row["sharpe"],
            "ratio",
            labels=("Sharpe theo chi phí", "Sharpe by cost level"),
        )
        add(
            f"ret_cost_{mult}",
            row["ann_return"],
            "pct",
            labels=("Lợi suất quy năm theo chi phí", "Annualised return by cost level"),
        )
    avg_cost = (
        statistics.fmean(g - n for g, n in zip(grosses, nets, strict=True)) if have_trades else None
    )
    gross_exp = statistics.fmean(grosses) if have_trades else None
    if avg_cost is None or avg_cost <= 0:
        breakeven = None
    else:
        breakeven = max(gross_exp / avg_cost, 0.0)  # type: ignore[operator]
    add(
        "gross_expectancy",
        gross_exp,
        "pct",
        labels=("Kỳ vọng mỗi giao dịch (gộp)", "Expectancy per trade (gross)"),
    )
    add(
        "avg_cost",
        avg_cost,
        "pct",
        labels=("Chi phí khứ hồi trung bình", "Average round-trip cost"),
    )
    add(
        "breakeven_mult",
        breakeven,
        "ratio",
        labels=("Hệ số chi phí hòa vốn", "Break-even cost multiple"),
    )

    # Vietnam rules
    rule_counts: dict[str, int] = {r: 0 for r in _RULES}
    hard = unmatched = 0
    violations: list[dict[str, Any]] = []
    checked = market is not None and have_trades
    if checked:
        rule_counts, hard, unmatched, violations = _rule_checks(tlist, market)  # type: ignore[arg-type]
    add("rules_checked", "yes" if checked else "no", "text")
    add("lot_size", 100, "int", labels=("Lô giao dịch (cổ phiếu)", "Board lot (shares)"))
    vi_rules = {
        "odd_lot": "Khối lượng không là bội số của lô",
        "outside_band": "Giá ngoài biên độ sàn–trần",
        "outside_range": "Giá ngoài khoảng thấp–cao trong ngày",
        "early_exit": "Bán trước T+2",
        "short_sale": "Bán khống",
        "limit_fill": "Khớp tại trần (mua) hoặc sàn (bán)",
    }
    en_rules = {
        "odd_lot": "Quantity not a multiple of the lot",
        "outside_band": "Price outside the floor-ceiling band",
        "outside_range": "Price outside the day's low-high range",
        "early_exit": "Exit before T+2",
        "short_sale": "Short sale",
        "limit_fill": "Fill at the ceiling (buy) or floor (sell)",
    }
    for rule in _RULES:
        add(
            f"v_{rule}",
            rule_counts[rule] if checked else None,
            "int",
            labels=(vi_rules[rule], en_rules[rule]),
        )
    add(
        "rule_violation_trades",
        hard if checked else None,
        "int",
        labels=("Giao dịch vi phạm quy tắc", "Trades breaking a rule"),
    )
    add(
        "rule_unmatched",
        unmatched if checked else None,
        "int",
        labels=("Giao dịch không có dữ liệu thị trường", "Trades without market data"),
    )

    # thresholds quoted in findings
    add("thr_trades", 30, "int")
    add("thr_obs", 250, "int")
    add("thr_dd", 0.25, "pct", 0)
    add("thr_kurt", 6, "int")
    add("thr_corr", 0.8, "ratio", 1)

    # verdict and findings
    sr, dsr, lo = perf["sharpe"], inference["dsr"], inference["boot_lo"]
    cost2 = sheet.value("sharpe_cost_2")
    if sr is None or sr <= 0 or dsr is None or dsr < 0.5:
        verdict = "not_supported"
    elif dsr >= CONFIDENCE and lo is not None and lo > 0 and (cost2 is None or cost2 > 0):
        verdict = "supported"
    else:
        verdict = "inconclusive"
    add("verdict", verdict, "text")
    add("exec_status", ("violations" if hard else "clean") if checked else "unchecked", "text")
    codes: list[tuple[str, str]] = []

    def find(code: str, level: str, condition: bool) -> None:
        if condition:
            codes.append((code, level))

    small = len(tlist) < 30 if basis == "trade" else len(rets) < 250
    find("sample_small", "warn", small)
    find("dsr_low", "warn", dsr is not None and dsr < CONFIDENCE)
    find("dsr_ok", "ok", dsr is not None and dsr >= CONFIDENCE)
    find("trials_single", "info", n_trials == 1)
    find("sharpe_nonpositive", "warn", sr is not None and sr <= 0)
    find("ci_zero", "warn", lo is not None and lo <= 0 < (sr or 0))
    find("ci_positive", "ok", lo is not None and lo > 0)
    find(
        "track_short",
        "warn",
        inference["min_trl_obs"] is not None and len(rets) < inference["min_trl_obs"],  # type: ignore[operator]
    )
    find("cost_fragile", "warn", cost2 is not None and cost2 <= 0)
    find("cost_ok", "ok", cost2 is not None and cost2 > 0)
    find(
        "cost_breakeven",
        "info",
        breakeven is not None and (gross_exp or 0) > 0 and (cost2 is None or cost2 > 0),
    )
    find("year_unstable", "warn", bool(negative))
    find("year_stable", "ok", not negative and len(years_rows) >= 2)
    turb_sr, calm_sr = regime_facts["turbulent"][2], regime_facts["calm"][2]
    find(
        "regime_gap", "warn", turb_sr is not None and calm_sr is not None and turb_sr < 0 <= calm_sr
    )
    find("drawdown_deep", "warn", perf["max_dd"] is not None and perf["max_dd"] < -0.25)  # type: ignore[operator]
    find("fat_tails", "info", perf["kurtosis"] is not None and perf["kurtosis"] > 6)  # type: ignore[operator]
    find(
        "bench_underperform",
        "warn",
        bool(bench_perf) and (same_perf["ann_return"] or 0) < (bench_perf["ann_return"] or 0),
    )  # type: ignore[operator]
    find("bench_corr_high", "info", bench_corr is not None and bench_corr > 0.8)
    find("rules_violated", "warn", checked and hard > 0)
    find("rules_clean", "ok", checked and hard == 0)
    find("limit_fills", "warn", checked and rule_counts["limit_fill"] > 0)
    find("rules_unchecked", "info", not checked)
    find("unmatched_trades", "info", checked and unmatched > 0)

    sheet.tables["findings"] = Table.from_rows(
        [{"code": c, "level": lv} for c, lv in codes], ("code", "level"), name="findings"
    )
    sheet.tables["equity"] = Table(equity_rows, name="equity")
    sheet.tables["by_year"] = Table.from_rows(
        years_rows, ("year", "obs", "sharpe", "total_return"), name="by_year"
    )
    sheet.tables["cost"] = Table.from_rows(
        cost_rows, ("multiple", "sharpe", "ann_return"), name="cost"
    )
    sheet.tables["regimes"] = Table.from_rows(
        regime_rows,
        ("regime", "bars", "share", "ann_return", "ann_vol", "sharpe", "hit_rate", "max_drawdown"),
        name="regimes",
    )
    sheet.tables["violations"] = Table.from_rows(
        violations[:500],
        ("trade", "symbol", "entry_date", "exit_date", "rule", "detail"),
        name="violations",
    )
    sheet.notes += [
        f"Seed {seed}; {BOOT_DRAWS} stationary block-bootstrap draws, mean block {block}.",
        "DSR uses the supplied cross-trial Sharpe variance."
        if sr_variance is not None
        else "DSR approximation: the cross-trial Sharpe variance is replaced by the sampling "
        "variance of the reported Sharpe; pass sr_variance for the real dispersion.",
        "Fees: commission per side plus sale tax from the venue schedule; minimum commission, "
        "slippage and market impact are not modelled.",
        "Inputs are taken as supplied by the client and were not independently verified.",
    ] + notes
    sheet.provenance.update(
        {
            "source": "client submission"
            if dataset is None
            else dataset.meta.get("source", "dataset"),
            "data_sha256": dataset.sha256()
            if dataset is not None
            else _inputs_sha256(trade_table, return_table),
            "inputs_sha256": _inputs_sha256(trade_table, return_table),
            "seed": seed,
        }
    )
    return sheet


def _inputs_sha256(trades: Table | None, returns: Table | None) -> str:
    import hashlib

    digest = hashlib.sha256()
    for table in (trades, returns):
        digest.update((table.to_csv() or "").encode("utf-8") if table is not None else b"-")
        digest.update(b"\x00")
    return digest.hexdigest()
