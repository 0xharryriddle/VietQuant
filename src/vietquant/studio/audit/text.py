"""Verdicts, findings and the bilingual audit article."""

# ruff: noqa: E501  (bilingual report prose is kept on one line per sentence)
from __future__ import annotations

from collections.abc import Sequence

from vietquant.studio.audit.engine import _RULES, COST_MULTIPLES
from vietquant.studio.facts import FactSheet
from vietquant.studio.writer import article_markdown, render

_VERDICT = {
    "supported": (
        "có bằng chứng thống kê về lợi thế sau chi phí và sau hiệu chỉnh số lần thử",
        "statistical evidence of an edge after costs and after adjusting for the number of trials",
    ),
    "inconclusive": (
        "chưa đủ bằng chứng thống kê để kết luận có lợi thế",
        "the evidence is not sufficient to conclude that an edge exists",
    ),
    "not_supported": (
        "không có bằng chứng thống kê về lợi thế sau chi phí và hiệu chỉnh",
        "no statistical evidence of an edge after costs and adjustment",
    ),
}
_EXEC = {
    "violations": (
        "{rule_violation_trades} trên {n_trades} giao dịch vi phạm quy tắc thị trường Việt Nam: "
        "kết quả này không thể tái lập trên thị trường thật.",
        "{rule_violation_trades} of {n_trades} trades break Vietnamese market rules: "
        "the result cannot be replicated on the live market.",
    ),
    "clean": (
        "Không phát hiện giao dịch nào vi phạm quy tắc thị trường Việt Nam đã kiểm tra.",
        "No trade breaks the Vietnamese market rules that were checked.",
    ),
    "unchecked": (
        "Quy tắc thị trường Việt Nam chưa được kiểm tra vì thiếu dữ liệu thị trường.",
        "Vietnamese market rules were not checked because no market data was supplied.",
    ),
}
_FINDINGS: dict[str, tuple[str, str]] = {
    "sample_small": (
        "Mẫu nhỏ: chỉ có {n_obs} quan sát và {n_trades} giao dịch; mọi ước lượng đều có sai số lớn "
        "(ngưỡng tham chiếu: {thr_trades} giao dịch hoặc {thr_obs} quan sát).",
        "Small sample: only {n_obs} observations and {n_trades} trades; every estimate carries a "
        "wide error (reference thresholds: {thr_trades} trades or {thr_obs} observations).",
    ),
    "dsr_low": (
        "DSR là {dsr}, thấp hơn mức tin cậy {conf}: sau khi tính {n_trials} lần thử, xác suất "
        "Sharpe thật dương chưa đủ cao (PSR chưa hiệu chỉnh là {psr}).",
        "DSR is {dsr}, below the {conf} confidence level: after accounting for {n_trials} trials, "
        "the probability that the true Sharpe exceeds zero is not high enough (unadjusted PSR is {psr}).",
    ),
    "dsr_ok": (
        "DSR là {dsr}, đạt mức tin cậy {conf} sau khi tính {n_trials} lần thử.",
        "DSR is {dsr}, meeting the {conf} confidence level after accounting for {n_trials} trials.",
    ),
    "trials_single": (
        "Chỉ khai báo {n_trials} lần thử. Nếu chiến lược được chọn từ nhiều biến thể, DSR bị đánh giá cao.",
        "Only {n_trials} trial was declared. If the strategy was picked from many variants, the DSR is overstated.",
    ),
    "sharpe_nonpositive": (
        "Sharpe là {sharpe}, không dương: mẫu không cho thấy lợi suất vượt rủi ro.",
        "Sharpe is {sharpe}, not positive: the sample shows no return above risk.",
    ),
    "ci_zero": (
        "Khoảng tin cậy {conf} của Sharpe, từ {boot_lo} đến {boot_hi}, chứa giá trị không: không loại trừ được "
        "việc Sharpe thật bằng không.",
        "The {conf} bootstrap interval of the Sharpe, from {boot_lo} to {boot_hi}, contains zero: "
        "a true Sharpe of zero cannot be ruled out.",
    ),
    "ci_positive": (
        "Khoảng tin cậy {conf} của Sharpe, từ {boot_lo} đến {boot_hi}, nằm hoàn toàn phía trên không.",
        "The {conf} bootstrap interval of the Sharpe, from {boot_lo} to {boot_hi}, lies entirely above zero.",
    ),
    "track_short": (
        "Cần ít nhất {min_trl_obs} quan sát (khoảng {min_trl_years} năm) để Sharpe này khác không ở mức "
        "tin cậy {conf}; mẫu hiện có {n_obs} quan sát.",
        "At least {min_trl_obs} observations (about {min_trl_years} years) are needed for this Sharpe "
        "to differ from zero at the {conf} level; the sample has {n_obs}.",
    ),
    "cost_fragile": (
        "Khi chi phí gấp {cost_mult_2} lần mức giả định, Sharpe còn {sharpe_cost_2}: kết quả nhạy với chi phí.",
        "At {cost_mult_2} times the assumed costs the Sharpe falls to {sharpe_cost_2}: the result is cost-sensitive.",
    ),
    "cost_ok": (
        "Khi chi phí gấp {cost_mult_2} lần mức giả định, Sharpe vẫn là {sharpe_cost_2}.",
        "At {cost_mult_2} times the assumed costs the Sharpe is still {sharpe_cost_2}.",
    ),
    "cost_breakeven": (
        "Chi phí hòa vốn bằng {breakeven_mult} lần mức giả định (kỳ vọng gộp {gross_expectancy} "
        "so với chi phí khứ hồi trung bình {avg_cost} mỗi giao dịch).",
        "Break-even cost is {breakeven_mult} times the assumed level (gross expectancy {gross_expectancy} "
        "against an average round-trip cost of {avg_cost} per trade).",
    ),
    "year_unstable": (
        "{n_neg_years} trên {n_years} năm có Sharpe âm: lợi suất không đều theo thời gian.",
        "{n_neg_years} of {n_years} years have a negative Sharpe: returns are not stable over time.",
    ),
    "year_stable": (
        "Sharpe dương ở cả {n_years} năm được đánh giá.",
        "The Sharpe is positive in all {n_years} years evaluated.",
    ),
    "regime_gap": (
        "Lợi thế biến mất ở pha biến động cao: Sharpe {reg_turb_sharpe} so với {reg_calm_sharpe} ở pha yên tĩnh.",
        "The edge disappears in the turbulent regime: Sharpe {reg_turb_sharpe} against {reg_calm_sharpe} in the calm regime.",
    ),
    "drawdown_deep": (
        "Sụt giảm tối đa {max_dd} vượt ngưỡng tham chiếu {thr_dd}, kéo dài {max_dd_obs} quan sát.",
        "Maximum drawdown of {max_dd} exceeds the {thr_dd} reference level and lasted {max_dd_obs} observations.",
    ),
    "fat_tails": (
        "Độ nhọn {kurtosis} (vượt {thr_kurt}): phân phối lợi suất có đuôi dày, Sharpe đánh giá thấp rủi ro đuôi.",
        "Kurtosis of {kurtosis} (above {thr_kurt}): returns have fat tails and the Sharpe understates tail risk.",
    ),
    "bench_underperform": (
        "Lợi suất quy năm {cmp_ann_return} thấp hơn benchmark {bench_name} ({bench_ann_return}).",
        "Annualised return of {cmp_ann_return} is below the {bench_name} benchmark ({bench_ann_return}).",
    ),
    "bench_corr_high": (
        "Tương quan với benchmark {bench_name} là {bench_corr} (trên {thr_corr}): phần lớn biến động "
        "có thể đến từ thị trường chung.",
        "Correlation with the {bench_name} benchmark is {bench_corr} (above {thr_corr}): much of the "
        "variation may come from the market itself.",
    ),
    "rules_violated": (
        "{rule_violation_trades} trên {n_trades} giao dịch vi phạm ít nhất một quy tắc cứng; chi tiết trong tệp rule_violations.csv.",
        "{rule_violation_trades} of {n_trades} trades break at least one hard rule; details are in rule_violations.csv.",
    ),
    "rules_clean": (
        "Mọi giao dịch có dữ liệu đều qua các kiểm tra lô, biên độ giá, T+2 và bán khống.",
        "Every trade with data passes the lot, price-band, T+2 and short-sale checks.",
    ),
    "limit_fills": (
        "{v_limit_fill} giao dịch khớp tại giá trần (khi mua) hoặc giá sàn (khi bán): lệnh có thể không khớp thực tế.",
        "{v_limit_fill} trades fill at the ceiling (buying) or the floor (selling): the order may not fill in practice.",
    ),
    "rules_unchecked": (
        "Chưa kiểm tra quy tắc thị trường Việt Nam do không có bộ dữ liệu thị trường.",
        "Vietnamese market rules were not checked because no market dataset was supplied.",
    ),
    "unmatched_trades": (
        "{rule_unmatched} giao dịch không có dòng dữ liệu cùng mã và ngày nên không kiểm tra được giá.",
        "{rule_unmatched} trades have no market row for their symbol and date, so prices could not be checked.",
    ),
}


def _md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def audit_article(sheet: FactSheet, lang: str, *, charts: Sequence[str] = ()) -> str:
    """Professional audit report (Markdown) from an audit fact sheet; ``charts`` lists image names."""
    if sheet.kind != "audit":
        raise ValueError(f"expected an audit fact sheet, got kind {sheet.kind!r}")
    if lang not in ("vi", "en"):
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    vi = lang == "vi"

    def r(vi_text: str, en_text: str) -> str:
        return render(vi_text if vi else en_text, sheet, lang)

    def label(key: str) -> str:
        fact = sheet.facts[key]
        return fact.label_vi if vi else fact.label_en

    def has(key: str) -> bool:
        return key in sheet.facts and sheet.facts[key].value is not None

    basis = sheet.value("basis")
    verdict = _VERDICT[sheet.value("verdict")][0 if vi else 1]
    exec_text = r(*_EXEC[sheet.value("exec_status")])
    sections: list[tuple[str, str]] = []

    if sheet.value("synthetic") == "yes":
        sections.append(
            (
                "Lưu ý về dữ liệu" if vi else "Data notice",
                "> "
                + (
                    "Dữ liệu thị trường dùng trong báo cáo này là dữ liệu mô phỏng; kết quả chỉ minh họa quy trình."
                    if vi
                    else "The market data used in this report is synthetic; the results only illustrate the process."
                ),
            )
        )
    # 1. summary box
    head = "Kết luận thống kê" if vi else "Statistical verdict"
    box = [
        f"> **{head}:** {verdict}.",
        ">",
        f"> {exec_text}",
        ">",
        "> "
        + r(
            "Sharpe {sharpe}, PSR {psr}, DSR {dsr} (số lần thử khai báo: {n_trials}); sụt giảm tối đa {max_dd}.",
            "Sharpe {sharpe}, PSR {psr}, DSR {dsr} (declared trials: {n_trials}); maximum drawdown {max_dd}.",
        ),
        ">",
        "> "
        + r(
            "Đây là nhận định thống kê về dữ liệu quá khứ đã nộp, không phải dự báo hay khuyến nghị đầu tư.",
            "This is a statistical assessment of the submitted historical data, not a forecast or investment advice.",
        ),
    ]
    sections.append(("Tóm tắt" if vi else "Summary", "\n".join(box)))

    # 2. scope
    basis_text = {
        "returns": (
            "chuỗi lợi suất do khách hàng cung cấp",
            "a return series supplied by the client",
        ),
        "daily": (
            "chuỗi lợi suất ngày dựng từ nhật ký giao dịch (tỷ trọng đều giữa các vị thế đang mở, tiền mặt khi không có vị thế)",
            "a daily return series built from the trade log (equal weight across open positions, cash when flat)",
        ),
        "trade": (
            "lợi suất ròng từng giao dịch, quy năm theo tần suất giao dịch (không có chuỗi ngày)",
            "per-trade net returns annualised by trade frequency (no daily series available)",
        ),
    }[basis]
    scope = r(
        "Phạm vi: {n_obs} quan sát từ {period_start} đến {period_end} ({years} năm), dựa trên "
        + basis_text[0]
        + ". Chi phí giả định: phí {fee_commission_bps} bps mỗi chiều và thuế bán {fee_tax_bps} bps.",
        "Scope: {n_obs} observations from {period_start} to {period_end} ({years} years), based on "
        + basis_text[1]
        + ". Assumed costs: {fee_commission_bps} bps commission per side and {fee_tax_bps} bps sale tax.",
    )
    sections.append(("Dữ liệu và phạm vi" if vi else "Data and scope", scope))

    # 3. performance
    keys = ["total_return", "ann_return", "ann_vol", "sharpe", "sortino", "max_dd", "calmar"]
    show_bench = has("bench_total_return")
    header = [("Chỉ số" if vi else "Metric"), ("Chiến lược" if vi else "Strategy")]
    # the benchmark covers fewer periods: the strategy is also shown over just those
    partial = show_bench and sheet.value("cmp_n") < sheet.value("n_obs")
    if partial:
        header.append("Chiến lược (cùng kỳ benchmark)" if vi else "Strategy (benchmark's periods)")
    if show_bench:
        header.append(r("Benchmark ({bench_name})", "Benchmark ({bench_name})"))
    rows = []
    for key in keys:
        row = [label(key), sheet.fmt(key, lang)]
        if partial:
            row.append(sheet.fmt(f"cmp_{key}", lang) if f"cmp_{key}" in sheet.facts else "—")
        if show_bench:
            bkey = "bench_sharpe" if key == "sharpe" else f"bench_{key}"
            row.append(sheet.fmt(bkey, lang) if bkey in sheet.facts else "—")
        rows.append(row)
    perf_body = [_md_table(header, rows), ""]
    perf_body.append(
        r(
            "Sụt giảm dài nhất kéo dài {max_dd_obs} quan sát; độ lệch {skew}, độ nhọn {kurtosis}.",
            "The longest drawdown lasted {max_dd_obs} observations; skewness {skew}, kurtosis {kurtosis}.",
        )
    )
    sections.append(("Hiệu quả đầu tư" if vi else "Performance", "\n".join(perf_body)))

    # 4. trades
    if has("n_trades"):
        trade_rows = [
            [label(k), sheet.fmt(k, lang)]
            for k in (
                "n_trades",
                "hit_rate",
                "avg_win",
                "avg_loss",
                "payoff",
                "profit_factor",
                "expectancy",
                "avg_hold",
            )
        ]
        sections.append(
            (
                "Thống kê giao dịch" if vi else "Trade statistics",
                _md_table(
                    [("Chỉ số" if vi else "Metric"), ("Giá trị" if vi else "Value")], trade_rows
                ),
            )
        )

    # 5. significance
    sig_rows = [
        [label(k), sheet.fmt(k, lang)]
        for k in ("psr", "dsr", "dsr_basis", "boot_lo", "boot_hi", "min_trl_years")
    ]
    sig_body = [
        r(
            "PSR là xác suất Sharpe thật dương khi tính đến độ lệch, độ nhọn và độ dài mẫu. "
            "DSR tính thêm việc đã thử {n_trials} biến thể. Khoảng bootstrap khối dùng mức tin cậy {conf}.",
            "PSR is the probability that the true Sharpe exceeds zero given skewness, kurtosis and sample length. "
            "DSR also accounts for having tried {n_trials} variants. The block-bootstrap interval uses the {conf} level.",
        ),
        "",
        _md_table([("Chỉ số" if vi else "Metric"), ("Giá trị" if vi else "Value")], sig_rows),
    ]
    sections.append(("Ý nghĩa thống kê" if vi else "Statistical significance", "\n".join(sig_body)))

    # 6. robustness
    rob: list[str] = []
    n_years = sheet.value("n_years")
    if n_years:
        year_rows = [
            [
                sheet.fmt(f"yr{k}_label", lang),
                sheet.fmt(f"yr{k}_obs", lang),
                sheet.fmt(f"yr{k}_sharpe", lang),
                sheet.fmt(f"yr{k}_return", lang),
            ]
            for k in range(1, n_years + 1)
        ]
        rob.append("**" + ("Theo năm" if vi else "By year") + "**\n")
        rob.append(
            _md_table(
                [
                    "Năm" if vi else "Year",
                    "Quan sát" if vi else "Observations",
                    "Sharpe",
                    "Lợi suất" if vi else "Return",
                ],
                year_rows,
            )
        )
        rob.append("")
    if has("reg_calm_sharpe") or has("reg_turb_sharpe"):
        rob.append("**" + ("Theo pha thị trường" if vi else "By market regime") + "**\n")
        rob.append(
            _md_table(
                [
                    "Pha" if vi else "Regime",
                    "Tỷ trọng" if vi else "Share",
                    "Lợi suất quy năm" if vi else "Annualised return",
                    "Sharpe",
                ],
                [
                    [
                        "Yên tĩnh" if vi else "Calm",
                        sheet.fmt("reg_calm_share", lang),
                        sheet.fmt("reg_calm_return", lang),
                        sheet.fmt("reg_calm_sharpe", lang),
                    ],
                    [
                        "Biến động cao" if vi else "Turbulent",
                        sheet.fmt("reg_turb_share", lang),
                        sheet.fmt("reg_turb_return", lang),
                        sheet.fmt("reg_turb_sharpe", lang),
                    ],
                ],
            )
        )
        rob.append(
            r(
                "Nhãn pha lấy từ mô hình nhảy thống kê hai trạng thái trên chỉ số. Hai trạng thái được ước lượng trên toàn bộ lịch sử chỉ số; mỗi phiên được xếp theo nhãn của phiên trước, nhãn này dùng giá đến phiên đó. Vì vậy phần chia theo pha mô tả quá khứ, không thể dùng để giao dịch.",
                "Regimes come from a two-state statistical jump model on the index. The two states are fitted on the whole index history; each session is classed by the previous session's label, which uses prices up to that close. The split therefore describes the past and could not have been traded.",
            )
        )
        rob.append("")
    if has("sharpe_cost_1"):
        rob.append("**" + ("Độ nhạy chi phí" if vi else "Cost sensitivity") + "**\n")
        rob.append(
            _md_table(
                [
                    "Hệ số chi phí" if vi else "Cost multiple",
                    "Sharpe",
                    "Lợi suất quy năm" if vi else "Annualised return",
                ],
                [
                    [
                        sheet.fmt(f"cost_mult_{m}", lang),
                        sheet.fmt(f"sharpe_cost_{m}", lang),
                        sheet.fmt(f"ret_cost_{m}", lang),
                    ]
                    for m in COST_MULTIPLES
                ],
            )
        )
        rob.append("")
    if has("breakeven_mult") and sheet.value("gross_expectancy") > 0:
        rob.append(
            r(
                "Chi phí hòa vốn: {breakeven_mult} lần mức giả định (kỳ vọng gộp {gross_expectancy}, chi phí khứ hồi trung bình {avg_cost} mỗi giao dịch).",
                "Break-even cost: {breakeven_mult} times the assumed level (gross expectancy {gross_expectancy}, average round-trip cost {avg_cost} per trade).",
            )
        )
    elif has("breakeven_mult"):
        rob.append(
            r(
                "Kỳ vọng mỗi giao dịch trước chi phí là {gross_expectancy}, không dương: không có mức chi phí hòa vốn.",
                "Expectancy per trade before costs is {gross_expectancy}, not positive: there is no break-even cost level.",
            )
        )
    if not rob:
        rob.append(
            r(
                "Không đủ dữ liệu để tính độ bền theo năm, pha thị trường hoặc chi phí.",
                "Not enough data for the by-year, regime or cost robustness checks.",
            )
        )
    sections.append(("Độ bền" if vi else "Robustness", "\n".join(rob).strip()))

    # 7. rules
    if sheet.value("rules_checked") == "yes":
        rule_rows = [[label(f"v_{rule}"), sheet.fmt(f"v_{rule}", lang)] for rule in _RULES]
        rule_body = [
            r(
                "Kiểm tra theo quy tắc sàn: lô {lot_size} cổ phiếu trên HOSE và HNX, giá trong biên độ sàn–trần "
                "của ngày, bán sau T+2, không bán khống. Số giao dịch bị gắn cờ theo từng quy tắc:",
                "Checks follow exchange rules: a {lot_size}-share lot on HOSE and HNX, a price inside the day's "
                "floor-ceiling band, sales no earlier than T+2, no short selling. Trades flagged per rule:",
            ),
            "",
            _md_table(
                [("Quy tắc" if vi else "Rule"), ("Số giao dịch" if vi else "Trades")], rule_rows
            ),
            "",
            r(
                "{rule_violation_trades} giao dịch vi phạm ít nhất một quy tắc cứng; {rule_unmatched} giao dịch thiếu dữ liệu thị trường.",
                "{rule_violation_trades} trades break at least one hard rule; {rule_unmatched} trades lack market data.",
            ),
        ]
        sections.append(
            (
                "Kiểm tra quy tắc thị trường Việt Nam" if vi else "Vietnam market rule checks",
                "\n".join(rule_body),
            )
        )
    else:
        sections.append(
            (
                "Kiểm tra quy tắc thị trường Việt Nam" if vi else "Vietnam market rule checks",
                r(*_FINDINGS["rules_unchecked"]),
            )
        )

    # 8. findings
    levels = {"warn": "⚠", "ok": "✓", "info": "•"}
    items = [
        f"- {levels[row['level']]} " + r(*_FINDINGS[str(row["code"])])  # type: ignore[index]
        for row in sheet.tables["findings"].rows()
    ]
    sections.append(("Phát hiện" if vi else "Findings", "\n".join(items) or "-"))

    # 9. method and limits
    method = [
        r(
            "Sharpe quy năm bằng căn bậc hai của {periods_per_year} kỳ mỗi năm; PSR và DSR theo Bailey và López de Prado.",
            "Sharpe is annualised with the square root of {periods_per_year} periods per year; PSR and DSR follow Bailey and López de Prado.",
        ),
        r(
            "DSR dùng phương sai lấy mẫu của chính Sharpe làm phương sai giữa các lần thử; nếu số lần thử khai báo thấp hơn thực tế, DSR bị đánh giá cao.",
            "DSR uses the sampling variance of the reported Sharpe as the variance across trials; if the declared number of trials is below the true one, the DSR is overstated.",
        ),
        r(
            "Khoảng tin cậy dùng bootstrap khối dừng với {boot_draws} lần lấy mẫu, độ dài khối trung bình {boot_block}.",
            "Intervals use a stationary block bootstrap with {boot_draws} draws and a mean block length of {boot_block}.",
        ),
        r(
            "Chi phí theo biểu phí sàn: phí môi giới mỗi chiều và thuế bán; không mô hình hóa phí tối thiểu, trượt giá hay tác động thị trường.",
            "Costs follow the exchange fee schedule: commission per side and sale tax; minimum fees, slippage and market impact are not modelled.",
        ),
        r(
            "Giới hạn: dữ liệu đầu vào do khách hàng cung cấp và không được xác minh độc lập; đánh giá này không thể xác nhận tín hiệu chỉ dùng thông tin quá khứ; "
            "kết quả quá khứ không dự báo kết quả tương lai.",
            "Limits: inputs are supplied by the client and not independently verified; the review cannot confirm that signals used only past information; "
            "past results do not predict future results.",
        ),
    ]
    sections.append(
        (
            "Phương pháp và giới hạn" if vi else "Method and limits",
            "\n".join(f"- {m}" for m in method),
        )
    )
    return article_markdown(sheet, lang, sections, charts=charts)
