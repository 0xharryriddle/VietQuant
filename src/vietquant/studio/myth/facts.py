"""``myth_facts``: the fact sheet of a myth result."""

# ruff: noqa: E501  (bilingual post/article templates and fact labels read best unwrapped)
from __future__ import annotations

from vietquant.studio.facts import FactSheet
from vietquant.studio.myth.run import MIN_HOLD, MythResult, _daily_returns, _sharpe_block, _verdict
from vietquant.studio.panel import MarketDataset
from vietquant.tables import Table

_CHARTS = ("summary", "trades", "random", "equity", "yearly")
_SYNTHETIC_PREFIX = {"vi": "[Dữ liệu mô phỏng] ", "en": "[Synthetic data] "}

_VERDICT_TEXT = {
    "supported": (
        "có bằng chứng thống kê (sau chi phí, so với vào lệnh ngẫu nhiên)",
        "statistically supported (after costs, versus random entries)",
    ),
    "no_evidence": ("không có bằng chứng sau chi phí", "no evidence after costs"),
    "contradicted": (
        "ngược với niềm tin: tín hiệu kém hơn vào lệnh ngẫu nhiên có ý nghĩa thống kê",
        "contradicted: the signal did significantly worse than random entries",
    ),
    "insufficient": ("chưa đủ mẫu để kết luận", "sample too small to conclude"),
}

_SHORT_VERDICT = {
    "supported": ("có bằng chứng", "supported"),
    "no_evidence": ("không có bằng chứng", "no evidence"),
    "contradicted": ("ngược niềm tin", "contradicted"),
    "insufficient": ("chưa đủ mẫu", "sample too small"),
}


def myth_facts(
    result: MythResult, dataset: MarketDataset, *, n_trials: int | None = None
) -> FactSheet:
    """Fact sheet for one result; ``n_trials`` (default: the batch size) feeds the DSR."""
    stats = result.stats
    trials = max(1, n_trials if n_trials is not None else stats["n_trials"])
    if trials != stats["n_trials"]:
        invested = [(p, u) for _, n, p, u in _daily_returns(result.daily) if n > 0]
        stats.update(_sharpe_block([p for p, _ in invested], [u for _, u in invested], trials))
        stats["n_trials"] = trials
        stats["verdict"] = _verdict(stats)
    myth = result.myth
    dates = dataset.dates()
    synthetic = dataset.meta.get("source") == "synthetic"
    sheet = FactSheet(
        "myth",
        dates[-1],
        _SYNTHETIC_PREFIX["vi"] * synthetic + f"Kiểm chứng huyền thoại: {myth.claim_vi}",
        _SYNTHETIC_PREFIX["en"] * synthetic + f"Myth check: {myth.claim_en}",
    )
    add = sheet.add
    add("name", myth.name, "text")
    add("claim_vi", myth.claim_vi, "text", label_vi="Niềm tin", label_en="Claim")
    add("claim_en", myth.claim_en, "text", label_vi="Niềm tin", label_en="Claim")
    add("symbols", stats["symbols"], "int", label_vi="Số mã", label_en="Symbols")
    add("sessions", stats["sessions"], "int", label_vi="Số phiên", label_en="Sessions")
    add("start", stats["start"], "date", label_vi="Tín hiệu đầu tiên", label_en="First signal")
    add("end", stats["end"], "date", label_vi="Tín hiệu cuối cùng", label_en="Last signal")
    add("hold_min", MIN_HOLD, "int", label_vi="Giữ tối thiểu (T+2)", label_en="Minimum hold (T+2)")
    add("hold", stats["hold"], "int", label_vi="Số phiên giữ", label_en="Sessions held")
    add("buy_cost", stats["buy_cost"], "pct", label_vi="Chi phí mua", label_en="Buy cost")
    add(
        "sell_cost",
        stats["sell_cost"],
        "pct",
        label_vi="Chi phí bán + thuế",
        label_en="Sell cost + tax",
    )
    add("signals", stats["signals"], "int", label_vi="Số tín hiệu", label_en="Signals")
    add("fills", stats["fills"], "int", label_vi="Lệnh khớp", label_en="Filled trades")
    add(
        "fill_rate",
        stats["fill_rate"],
        "pct",
        decimals=1,
        label_vi="Tỷ lệ khớp",
        label_en="Fill rate",
    )
    add(
        "unfilled",
        stats["unfilled"],
        "int",
        label_vi="Không khớp (trần)",
        label_en="Unfilled (ceiling)",
    )
    add(
        "unresolved",
        stats["unresolved"],
        "int",
        label_vi="Chưa thoát được",
        label_en="Unresolved exits",
    )
    add(
        "dropped",
        stats["no_next"] + stats["unresolved"],
        "int",
        label_vi="Tín hiệu bị bỏ (quá gần cuối dữ liệu)",
        label_en="Signals dropped (too close to data end)",
    )
    add(
        "floor_rolls",
        stats["floor_rolls"],
        "int",
        label_vi="Lùi thoát vì sàn",
        label_en="Floor exit rolls",
    )
    add(
        "mean_net",
        stats["mean_net"],
        "pct",
        label_vi="Lợi suất ròng TB/lệnh",
        label_en="Mean net return per trade",
    )
    add("median_net", stats["median_net"], "pct", label_vi="Trung vị", label_en="Median net return")
    add("hit_rate", stats["hit_rate"], "pct", decimals=1, label_vi="Tỷ lệ lãi", label_en="Hit rate")
    add(
        "mean_excess",
        stats["mean_excess"],
        "pct",
        label_vi="Vượt thị trường cùng ngày",
        label_en="Excess vs same-day universe",
    )
    add(
        "ci_level",
        stats["ci_level"],
        "pct",
        decimals=0,
        label_vi="Mức tin cậy",
        label_en="Confidence level",
    )
    add("ci_low", stats["ci_low"], "pct", label_vi="CI dưới", label_en="CI low")
    add("ci_high", stats["ci_high"], "pct", label_vi="CI trên", label_en="CI high")
    add(
        "n_random",
        stats["n_random"],
        "int",
        label_vi="Số lần vào ngẫu nhiên",
        label_en="Random-entry draws",
    )
    add(
        "random_mean",
        stats["random_mean"],
        "pct",
        label_vi="TB vào ngẫu nhiên",
        label_en="Random-entry mean",
    )
    add(
        "p_value",
        stats["p_value"],
        "ratio",
        decimals=3,
        label_vi="p-value hoán vị",
        label_en="Permutation p-value",
    )
    add("t_stat", stats["t_stat"], "number", label_vi="t theo ngày", label_en="Date-clustered t")
    if stats.get("q_value") is not None:
        add(
            "q_value",
            stats["q_value"],
            "ratio",
            decimals=3,
            label_vi="q-value (BH)",
            label_en="BH q-value",
        )
    add(
        "raw_mean",
        stats["raw_mean"],
        "pct",
        label_vi="Đóng cửa phiên sau (không giao dịch được)",
        label_en="Next-close return (not tradable)",
    )
    add(
        "raw_excess",
        stats["raw_excess"],
        "pct",
        label_vi="Chênh lệch so với thị trường (không giao dịch được)",
        label_en="Next-close excess (not tradable)",
    )
    add(
        "raw_hit",
        stats["raw_hit"],
        "pct",
        decimals=1,
        label_vi="Tỷ lệ tăng phiên sau",
        label_en="Share rising next session",
    )
    add(
        "sharpe",
        stats["sharpe"],
        "number",
        label_vi="Sharpe danh mục tín hiệu",
        label_en="Signal portfolio Sharpe",
    )
    add(
        "universe_sharpe",
        stats["universe_sharpe"],
        "number",
        label_vi="Sharpe thị trường",
        label_en="Universe Sharpe",
    )
    add("psr", stats["psr"], "ratio", label_vi="PSR", label_en="PSR")
    add("dsr", stats["dsr"], "ratio", label_vi="DSR", label_en="DSR")
    add("n_trials", trials, "int", label_vi="Số giả thuyết đã thử", label_en="Hypotheses tested")
    verdict_vi, verdict_en = _VERDICT_TEXT[stats["verdict"]]
    add("verdict_vi", verdict_vi, "text", label_vi="Kết luận", label_en="Verdict")
    add("verdict_en", verdict_en, "text", label_vi="Kết luận", label_en="Verdict")
    if len(result.daily):
        equity = list(result.daily["portfolio_equity"])
        low = min(range(len(equity)), key=equity.__getitem__)
        add(
            "equity_end",
            equity[-1],
            "ratio",
            label_vi="Đường vốn tín hiệu",
            label_en="Signal equity",
        )
        add("equity_low", equity[low], "ratio", label_vi="Đáy đường vốn", label_en="Equity low")
        add("equity_low_date", result.daily["date"][low], "date")
        add(
            "universe_end",
            result.daily["universe_equity"][-1],
            "ratio",
            label_vi="Đường vốn toàn thị trường",
            label_en="Universe equity",
        )

    yearly = stats["yearly"]
    add("years_total", len(yearly), "int", label_vi="Số năm có lệnh", label_en="Years with trades")
    add(
        "years_pos",
        sum(1 for y in yearly if y["mean_net"] > 0),
        "int",
        label_vi="Số năm lãi ròng",
        label_en="Years with positive net return",
    )
    for n, y in enumerate(yearly, 1):
        add(f"yr{n}_label", str(y["year"]), "text")
        add(f"yr{n}_trades", y["trades"], "int")
        add(f"yr{n}_mean", y["mean_net"], "pct")
        add(f"yr{n}_excess", y["mean_excess"], "pct")
        add(f"yr{n}_hit", y["hit_rate"], "pct", decimals=1)
    sheet.tables["yearly"] = Table.from_rows(
        [{**y, "year": str(y["year"])} for y in yearly],
        ("year", "trades", "mean_net", "mean_excess", "hit_rate"),
        name="yearly",
    )
    sheet.notes += [
        f"Myth: {myth.name}. Signal flagged at the close of day t using data up to t.",
        "Entry at the next session's open; unfilled when that open equals the ceiling; "
        "T+2 so the exit is the close of the hold-th session counting the entry day "
        "(minimum 3); an exit close at the floor rolls to the next session.",
        "Costs: EQUITY_FEES, 15 bps commission per side plus 10 bps sale tax.",
        "Returns chain close/ref per day (ref adjusted on ex-rights days), so dividends do not "
        "create fake losses; signals needing price levels use ref-chained adjusted closes.",
        "Excess = net return minus the mean net return of all fillable entries on the same "
        "signal date. Permutation p-value: two-sided, same-date random entries, same count per day.",
        "Date-clustered t averages trades per signal date first; the CI is a block bootstrap "
        "over dates of the per-trade mean.",
        "Sharpe/PSR/DSR: equal-weight daily portfolio of open signal trades, net of costs, over "
        "sessions with at least one position; DSR deflates by the number of hypotheses tested.",
        "Next-session close-to-close return is shown for the literal claim only; it cannot be "
        "traded (T+2).",
        f"Seed {stats['seed']}; data source: {dataset.meta.get('source', 'unknown')}.",
    ]
    if dataset.meta.get("source") == "synthetic":
        sheet.notes.append(
            "The dataset is synthetic: results illustrate the method, not the market."
        )
    sheet.provenance.update(
        {
            "data_sha256": dataset.sha256(),
            "source": dataset.meta.get("source", ""),
            "verdict": stats["verdict"],
            "seed": stats["seed"],
        }
    )
    return sheet
