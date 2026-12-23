"""Evidence charts, the case-study carousel and the audit bundle."""

# ruff: noqa: E501  (bilingual report prose is kept on one line per sentence)
from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path

from vietquant.studio.audit.core import audit
from vietquant.studio.audit.engine import CHART_STEMS
from vietquant.studio.audit.text import audit_article
from vietquant.studio.bundle import verify_bundle, write_bundle
from vietquant.studio.facts import FactSheet
from vietquant.studio.panel import MarketDataset
from vietquant.studio.textcheck import finalize_thread
from vietquant.studio.writer import Draft, render
from vietquant.tables import Table


def audit_charts(
    sheet: FactSheet, *, brand: str = "VietQuant", langs: Sequence[str] = ("vi", "en")
) -> dict[str, bytes]:
    """PNG evidence charts named ``<stem>.<lang>`` (stems in :data:`CHART_STEMS`).

    Needs matplotlib (extra ``studio`` of vietquant-agents); raises ``ImportError`` otherwise.
    """
    from vietquant.studio import charts as ch

    equity = sheet.tables["equity"]
    by_year = sheet.tables["by_year"]
    cost = sheet.tables["cost"]
    days = list(equity["date"])
    source = str(sheet.provenance.get("source", "client submission"))
    sha = str(sheet.provenance.get("data_sha256") or "")
    out: dict[str, bytes] = {}
    for lang in langs:
        vi = lang == "vi"
        meta = ch.ChartMeta(lang, sheet.as_of, source, sha, brand)
        series = {("Vốn" if vi else "Equity"): list(zip(days, equity["equity"], strict=True))}
        if any(b is not None for b in equity["benchmark"]):
            pairs = [
                (d, b) for d, b in zip(days, equity["benchmark"], strict=True) if b is not None
            ]
            series[str(sheet.value("bench_name") or "Benchmark")] = pairs
        out[f"equity.{lang}"] = ch.line_chart(
            series,
            title="Đường vốn (gốc 1)" if vi else "Equity curve (start = 1)",
            subtitle="Sau chi phí" if vi else "Net of costs",
            meta=meta,
            hlines=[1.0],
        )
        out[f"drawdown.{lang}"] = ch.line_chart(
            {("Sụt giảm" if vi else "Drawdown"): list(zip(days, equity["drawdown"], strict=True))},
            title="Sụt giảm từ đỉnh" if vi else "Drawdown from peak",
            subtitle="Khoảng cách tới đỉnh gần nhất" if vi else "Distance below the running peak",
            meta=meta,
            value_kind="pct",
        )
        if len(by_year):
            out[f"sharpe_year.{lang}"] = ch.bar_chart(
                [str(y) for y in by_year["year"]],
                [0.0 if s is None else s for s in by_year["sharpe"]],
                title="Sharpe theo năm" if vi else "Sharpe by year",
                meta=meta,
                value_kind="number",
            )
        if len(cost):
            out[f"cost.{lang}"] = ch.bar_chart(
                [f"{m}×" for m in cost["multiple"]],
                [0.0 if s is None else s for s in cost["sharpe"]],
                title="Sharpe theo mức chi phí" if vi else "Sharpe by cost level",
                subtitle="Bội số của biểu phí giả định"
                if vi
                else "Multiples of the assumed fee schedule",
                meta=meta,
                value_kind="number",
            )
        rows = [
            (sheet.facts[k].label_vi if vi else sheet.facts[k].label_en, sheet.fmt(k, lang))
            for k in ("ann_return", "sharpe", "max_dd", "psr", "dsr")
        ]
        out[f"card.{lang}"] = ch.stat_card(
            "Đánh giá độc lập chiến lược" if vi else "Independent strategy review", rows, meta=meta
        )
    return out


# --------------------------------------------------------------------------- thread + bundle

_CASE_STUDY = {
    "vi": (
        "Đánh giá ẩn danh một chiến lược: Sharpe {sharpe}. Sau khi hiệu chỉnh cho {n_trials} lần thử, "
        "xác suất Sharpe thật dương (DSR) là {dsr}.",
        "Lợi suất quy năm {ann_return}, biến động {ann_vol}, sụt giảm tối đa {max_dd}; PSR {psr}.",
        "Chi phí là điểm yếu thường gặp: gấp {cost_mult_2} lần chi phí thì Sharpe còn {sharpe_cost_2}, "
        "gấp {cost_mult_3} lần còn {sharpe_cost_3}.",
        "Kiểm tra quy tắc thị trường (lô {lot_size} cổ phiếu, biên độ giá, T+2, không bán khống): "
        "{rule_violation_trades} trên {n_trades} giao dịch vi phạm.",
        "Phương pháp: PSR và DSR theo Bailey và López de Prado, bootstrap khối {boot_draws} lần, "
        "phí {fee_commission_bps} bps mỗi chiều cộng thuế bán {fee_tax_bps} bps.",
    ),
    "en": (
        "Reviewing an anonymised strategy: Sharpe {sharpe}. After adjusting for {n_trials} trials, "
        "the probability that the true Sharpe is positive (DSR) is {dsr}.",
        "Annualised return {ann_return}, volatility {ann_vol}, maximum drawdown {max_dd}; PSR {psr}.",
        "Costs are a common weak point: at {cost_mult_2} times the costs the Sharpe is {sharpe_cost_2}, "
        "at {cost_mult_3} times it is {sharpe_cost_3}.",
        "Market rule checks ({lot_size}-share lot, price band, T+2, no short selling): "
        "{rule_violation_trades} of {n_trades} trades break a rule.",
        "Method: PSR and DSR after Bailey and López de Prado, {boot_draws} block-bootstrap draws, "
        "{fee_commission_bps} bps commission per side plus {fee_tax_bps} bps sale tax.",
    ),
}
# Chart attached to each case-study post (by position), when it was drawn.
_CASE_STUDY_IMAGES = ("card", "equity", "cost", None, None)


def _case_study(sheet: FactSheet, lang: str, charts: Collection[str] = ()) -> list[str]:
    posts = []
    word = "ảnh" if lang == "vi" else "image"
    for i, template in enumerate(_CASE_STUDY[lang]):
        if i == 2 and not sheet.value("sharpe_cost_2") and sheet.value("sharpe_cost_1") is None:
            continue
        if i == 3 and sheet.value("rules_checked") != "yes":
            continue
        post = render(template, sheet, lang)
        stem = _CASE_STUDY_IMAGES[i]
        if stem is not None and f"{stem}.{lang}" in charts:
            post += f" [{word}: {stem}.{lang}]"
        posts.append(post)
    if sheet.value("synthetic") == "yes" and posts:
        posts[0] = ("[Dữ liệu mô phỏng] " if lang == "vi" else "[Synthetic data] ") + posts[0]
    return finalize_thread(posts, lang, sheet)


def build_audit_report(
    out_dir: str | Path,
    *,
    trades: Table | str | Path | None = None,
    returns: Table | str | Path | None = None,
    dataset: MarketDataset | None = None,
    n_trials: int = 1,
    sr_variance: float | None = None,
    client: str = "",
    langs: Sequence[str] = ("vi", "en"),
    brand: str = "VietQuant",
    seed: int = 0,
) -> Path:
    """Run the audit and write a verified bundle (articles, anonymised case-study thread, charts).

    ``client`` is shown in the report title only.  Without matplotlib the charts are skipped and
    the manifest notes say so.  The bundle also carries ``rule_violations.csv`` when trades broke
    a rule.  Raises ``ValueError`` if the finished bundle does not verify.
    """
    sheet = audit(
        trades=trades,
        returns=returns,
        dataset=dataset,
        n_trials=n_trials,
        sr_variance=sr_variance,
        seed=seed,
    )
    charts: dict[str, bytes] = {}
    try:
        charts = audit_charts(sheet, brand=brand, langs=langs)
    except ImportError:
        from vietquant.distribution import extra_install_command

        sheet.notes.append(
            f"Images skipped: matplotlib is not installed ({extra_install_command('studio')})."
        )
    if client:
        sheet.add("client", client, "text", label_vi="Khách hàng", label_en="Client")
        sheet.title_vi = f"{sheet.title_vi} — {client}"
        sheet.title_en = f"{sheet.title_en} — {client}"
    threads: dict[str, list[str]] = {}
    articles: dict[str, str] = {}
    for lang in langs:
        names = [stem for stem in CHART_STEMS if f"{stem}.{lang}" in charts]
        articles[lang] = audit_article(sheet, lang, charts=[f"{n}.{lang}" for n in names])
        threads[lang] = _case_study(sheet, lang, charts)
    files: dict[str, bytes | str] = {}
    violations = sheet.tables["violations"]
    if len(violations):
        files["rule_violations.csv"] = violations.to_csv() or ""
    root = write_bundle(out_dir, sheet, Draft(threads, articles), charts=charts, files=files)
    problems = verify_bundle(root)
    if problems:
        raise ValueError("audit bundle failed verification: " + "; ".join(problems))
    return root
