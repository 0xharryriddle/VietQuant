"""Render a Research Card as Markdown or a self-contained HTML page.

Both forms embed the card JSON (an HTML comment in Markdown, a ``<script type=
"application/vnd.vietquant.card+json">`` block in HTML), so :func:`~vietquant.card.load_card`
reads them back and the hashes still verify.  The HTML page uses the design tokens of
``viz/assets/dashboard.css`` (the single source of the palette, see ``docs/design.md``): the claim
opens the page as the run statement, a mono provenance line follows, at most four headline
figures carry their context, the rest sit in a two-column list, and the verdict is a word, never
a colour alone.  No scripts run and nothing is fetched.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from html import escape

from vietquant.card.command import replay_problem
from vietquant.card.findings import translate_finding
from vietquant.card.model import Metric, ResearchCard
from vietquant.card.page import NAV_CSS, cut, docs_links, head_tags, runner_label, tokens_css
from vietquant.viz.svg import decimate

__all__ = ["format_metric", "to_html", "to_markdown"]

_WORDS = {
    "en": {
        "supported": "Supported",
        "not_supported": "Not supported",
        "inconclusive": "Inconclusive",
        "descriptive": "Descriptive",
        "refused": "Refused",
        "question": "Question",
        "hypothesis": "Hypothesis",
        "evidence": "Evidence",
        "metrics": "Figures",
        "limits": "Limits",
        "sources": "Sources",
        "cost": "Cost",
        "provenance": "Provenance",
        "reproduce": "Rerun command",
        "command": "Recorded command (not rerun by vietquant card reproduce)",
        "rule": "Decision rule",
        "equity": "Equity curve",
        "trials": "Trials counted",
        "dsr": "Deflated Sharpe probability",
        "pbo": "Probability of backtest overfitting",
        "audit": "Look-ahead audit",
        "lockbox": "Lockbox",
        "not_computed": "Not computed",
        "card": "card",
        "result": "result",
        "findings": "Diagnostics",
        "verdict": "Verdict",
        "none": "none",
        "seconds": "s",
        "wall": "Wall time",
        "cpu": "CPU time",
        "trial_count": "Trials",
        "tokens": "Language-model tokens",
        "disclaimer": "Statistics on historical or simulated data, not investment advice.",
    },
    "vi": {
        "supported": "Được ủng hộ",
        "not_supported": "Không được ủng hộ",
        "inconclusive": "Chưa đủ bằng chứng",
        "descriptive": "Mô tả",
        "refused": "Từ chối",
        "question": "Câu hỏi",
        "hypothesis": "Giả thuyết",
        "evidence": "Bằng chứng",
        "metrics": "Số liệu",
        "limits": "Giới hạn",
        "sources": "Nguồn",
        "cost": "Chi phí",
        "provenance": "Nguồn gốc",
        "reproduce": "Lệnh chạy lại",
        "command": "Lệnh đã ghi (vietquant card reproduce không chạy lại lệnh này)",
        "rule": "Quy tắc kết luận",
        "equity": "Đường vốn",
        "trials": "Số lần thử được đếm",
        "dsr": "Xác suất Sharpe giảm phát",
        "pbo": "Xác suất backtest quá khớp",
        "audit": "Kiểm tra nhìn trước",
        "lockbox": "Hộp khóa (lockbox)",
        "not_computed": "Chưa tính",
        "card": "thẻ",
        "result": "kết quả",
        "findings": "Chẩn đoán",
        "verdict": "Kết luận",
        "none": "không có",
        "seconds": "giây",
        "wall": "Thời gian thực",
        "cpu": "Thời gian CPU",
        "trial_count": "Số lần thử",
        "tokens": "Token mô hình ngôn ngữ",
        "disclaimer": "Thống kê từ dữ liệu quá khứ hoặc mô phỏng, không phải khuyến nghị đầu tư.",
    },
}
_UNIT_WORD = {
    "en": {"bps": " bps", "days": " days", "years": " years", "usd": " USD"},
    "vi": {"bps": " bps", "days": " ngày", "years": " năm", "usd": " USD"},
}


def format_metric(metric: Metric, lang: str) -> str:
    """Display text of ``metric`` in ``lang`` (vi ``1.234,5``, en ``1,234.5``)."""
    from vietquant.studio.facts import format_value

    value = metric.value
    if value is None:
        return "—"
    if metric.unit == "text" or isinstance(value, str):
        return str(value)
    kind = {"pct": "pct", "pp": "pp", "int": "int", "vnd": "vnd"}.get(metric.unit, "number")
    text = format_value(value, kind, lang, decimals=metric.decimals)
    text = text.replace("-", "−") if text.startswith("-") else text
    return text + _UNIT_WORD[lang].get(metric.unit, "")


def _words(card: ResearchCard) -> dict[str, str]:
    return _WORDS[card.lang]


def _command_heading(card: ResearchCard, command: object) -> str:
    """The rerun heading for a command ``vietquant card reproduce`` replays, else a plain one."""
    w = _words(card)
    return w["reproduce"] if replay_problem(command) is None else w["command"]


_EVIDENCE_LABELS = {
    "en": {
        "n_obs": "Observations",
        "eligibility": "Eligibility",
        "eligibility_reasons": "Reasons",
        "periods_per_year": "Periods per year",
        "return_basis": "Return basis",
        "psr": "Probabilistic Sharpe ratio",
        "deflated_sharpe_iid": "Deflated Sharpe probability if returns were independent",
        "autocorrelation": "Return autocorrelation the Sharpe tests allow for",
        "pbo_se": "Standard error of the overfitting probability",
        "prob_oos_loss": "Probability of an out-of-sample loss",
        "answered": "Items answered",
        "missing": "Items missing",
        "runner": "Runner",
        "task_set": "Task set",
        "task_set_sha256": "Task-set hash",
        "subset_sha256": "Subset hash",
        "bootstrap_resamples": "Bootstrap resamples",
    },
    "vi": {
        "n_obs": "Số quan sát",
        "eligibility": "Mức đủ điều kiện",
        "eligibility_reasons": "Lý do",
        "periods_per_year": "Số kỳ mỗi năm",
        "return_basis": "Cơ sở lợi suất",
        "psr": "Xác suất Sharpe (PSR)",
        "deflated_sharpe_iid": "Xác suất Sharpe giảm phát nếu lợi suất độc lập",
        "autocorrelation": "Tự tương quan lợi suất được tính trong kiểm định Sharpe",
        "pbo_se": "Sai số chuẩn của xác suất quá khớp",
        "prob_oos_loss": "Xác suất lỗ ngoài mẫu",
        "answered": "Số câu đã trả lời",
        "missing": "Số câu thiếu",
        "runner": "Cách chạy",
        "task_set": "Bộ câu hỏi",
        "task_set_sha256": "Mã băm bộ câu hỏi",
        "subset_sha256": "Mã băm tập con",
        "bootstrap_resamples": "Số lần lấy mẫu lại",
    },
}
_EVIDENCE_UNITS = {
    "psr": ("pct", 0),
    "deflated_sharpe_iid": ("pct", 0),
    "autocorrelation": ("number", 2),
    "pbo_se": ("pct", 0),
    "prob_oos_loss": ("pct", 0),
    "n_obs": ("int", 0),
    "answered": ("int", 0),
    "missing": ("int", 0),
    "bootstrap_resamples": ("int", 0),
}
_STATE_WORDS = {
    "en": {
        "pass": "Passed",
        "limited": "Limited",
        "blocked": "Blocked",
        "eligible_within_record": "Eligible within the recorded study",
        "raw": "Raw (zero hurdle)",
        "excess_annual": "Excess over annual rate",
        "excess_series": "Excess over rate series",
        "fail": "Failed",
        "inconclusive": "Inconclusive",
        "not_run": "Not run",
        "not_used": "Not used",
        "opened": "Opened",
    },
    "vi": {
        "pass": "Đạt",
        "limited": "Hạn chế",
        "blocked": "Bị chặn",
        "eligible_within_record": "Đủ điều kiện trong nghiên cứu đã ghi",
        "raw": "Gốc (lãi suất đối chiếu bằng 0)",
        "excess_annual": "Vượt lãi suất năm",
        "excess_series": "Vượt chuỗi lãi suất",
        "fail": "Không đạt",
        "inconclusive": "Chưa đủ bằng chứng",
        "not_run": "Chưa chạy",
        "not_used": "Chưa dùng",
        "opened": "Đã mở",
    },
}
_STUDY_REASONS = {
    "contaminated": ("The holdout was contaminated.", "Tập giữ lại đã bị nhiễm."),
    "touching_lockbox": ("Trials used holdout data.", "Có lần thử dùng dữ liệu giữ lại."),
    "after_open": (
        "Trials were added after the holdout was opened.",
        "Có lần thử được thêm sau khi mở tập giữ lại.",
    ),
    "lockbox_data_changed": ("The holdout data changed.", "Dữ liệu giữ lại đã thay đổi."),
    "lockbox_reused": (
        "Another study opened this holdout, or one it cannot be told apart from.",
        "Nghiên cứu khác đã mở tập giữ lại này, hoặc một tập không phân biệt được với nó.",
    ),
    "lockbox_incomplete": (
        "A holdout run did not finish successfully.",
        "Có lần kiểm tra trên tập giữ lại không hoàn tất.",
    ),
    "late_seal": (
        "The holdout was sealed after trials began.",
        "Tập giữ lại được niêm phong sau khi bắt đầu thử.",
    ),
    "ledger_gap": (
        "Trial records are missing or out of sequence.",
        "Nhật ký thử nghiệm thiếu bản ghi hoặc sai thứ tự.",
    ),
    "mixed_clocks_or_bases": (
        "Return frequencies or risk-free assumptions differ.",
        "Tần suất lợi suất hoặc giả định lãi suất phi rủi ro khác nhau.",
    ),
    "unsealed": ("No holdout was sealed.", "Chưa niêm phong tập giữ lại."),
    "unknown_seal_order": (
        "The seal time relative to the trials is unknown.",
        "Không rõ tập giữ lại được niêm phong trước hay sau các lần thử.",
    ),
    "lockbox_reuse_unknown": (
        "An older record of another study's holdout overlaps these dates without naming its "
        "symbols.",
        "Bản ghi cũ về tập giữ lại của một nghiên cứu khác trùng khoảng thời gian này nhưng "
        "không ghi mã.",
    ),
    "unstamped": ("Some trials have no timestamps.", "Có lần thử thiếu mốc thời gian."),
    "unknown_basis": ("The return convention is unknown.", "Chưa rõ quy ước tính lợi suất."),
    "incomplete_cohort": (
        "Not all trials share a time grid.",
        "Các lần thử không cùng trục thời gian.",
    ),
    "insufficient": ("Not enough comparable observations.", "Không đủ quan sát có thể so sánh."),
    "repeated_configs": ("Some configurations were repeated.", "Có cấu hình được thử nhiều lần."),
    "high_pbo": ("PBO exceeds 50%.", "PBO vượt 50%."),
    "pbo_unavailable": ("PBO could not be estimated.", "Không ước tính được PBO."),
    "low_trial_dispersion": (
        "The trials' Sharpe ratios vary less than unskilled trials with the same correlations "
        "would; they look like a selected subset.",
        "Sharpe của các lần thử dao động ít hơn mức của các lần thử không có kỹ năng với cùng "
        "tương quan; chúng giống một tập con đã được chọn lọc.",
    ),
    "seen_in_other_study": (
        "Some trials were already recorded in another study, so too few trials are counted here.",
        "Có lần thử đã được ghi trong nghiên cứu khác, nên số lần thử ở đây bị đếm thiếu.",
    ),
}
_HASH_KEYS = ("task_set_sha256", "subset_sha256")


def _state(value: object, lang: str) -> str:
    if value is None:
        return "—"
    return _STATE_WORDS[lang].get(str(value), str(value))


def _eligibility_suffix(card: ResearchCard) -> str:
    value = card.evidence.get("eligibility")
    if not value:
        return ""
    label = _EVIDENCE_LABELS[card.lang]["eligibility"]
    return f" · {label}: {_state(value, card.lang)}"


def _evidence_rows(card: ResearchCard) -> list[tuple[str, str]]:
    """Label and value rows of the evidence; the claim's own figures are not repeated and the
    decision rule is shown under the verdict (:func:`_decision_rule`)."""
    w, lang = _words(card), card.lang
    ev = card.evidence
    shown = {m.key for m in card.metrics}
    rows: list[tuple[str, str]] = []
    trials = ev.get("trials")
    if isinstance(trials, dict):
        n = trials.get("n")
        budget = trials.get("budget")
        rows.append((w["trials"], f"{n}" + (f" / {budget}" if budget else "")))
    elif trials is not None:
        rows.append((w["trials"], str(trials)))
    for key, label in (("deflated_sharpe", "dsr"), ("pbo", "pbo")):
        if key in shown or key not in ev:
            continue
        value = ev[key]
        if isinstance(value, int | float) and not isinstance(value, bool):
            rows.append((w[label], format_metric(Metric(key, key, value, "pct", 0), lang)))
        else:
            rows.append((w[label], w["not_computed"] if value is None else str(value)))
    if "lookahead_audit" in ev:
        state = _state(ev["lookahead_audit"], lang)
        if "lookahead_checked" in ev and "lookahead_candidates" in ev:
            state += f" ({ev['lookahead_checked']}/{ev['lookahead_candidates']})"
        rows.append((w["audit"], state))
    if "lockbox" in ev:
        rows.append((w["lockbox"], _state(ev["lockbox"], lang)))
    labels = _EVIDENCE_LABELS[lang]
    for key, label in labels.items():
        if key == "eligibility" or key not in ev or key in shown:
            continue
        if key == "pbo_se" and "pbo" in shown:  # that figure's context already gives its error
            continue
        value = ev[key]
        if key == "return_basis":
            text = _state(value, lang)
        elif key == "eligibility_reasons" and isinstance(value, list | tuple):
            if not value:
                continue
            index = 1 if lang == "vi" else 0
            text = " ".join(
                _STUDY_REASONS[code][index] if code in _STUDY_REASONS else code
                for code in map(str, value)
            )
        elif key == "runner":
            text = runner_label(str(value), lang)
        elif key in _HASH_KEYS:
            text = str(value)[:12]
        elif key in _EVIDENCE_UNITS and isinstance(value, int | float):
            unit, decimals = _EVIDENCE_UNITS[key]
            text = format_metric(Metric(key, key, value, unit, decimals), lang)
        elif isinstance(value, float):
            text = format_metric(Metric(key, key, value, "number", 3), lang)
        elif isinstance(value, str | int | bool):
            text = str(value)
        else:
            continue
        rows.append((label, text))
    return rows


def _decision_rule(card: ResearchCard) -> str:
    rule = card.evidence.get("rejection_rule")
    return rule.strip() if isinstance(rule, str) else ""


def _findings(card: ResearchCard) -> list[tuple[str, str, str]]:
    """``(severity word, title, fix)`` per finding, in the card's language."""
    out = []
    for item in card.evidence.get("findings", []) or []:
        if isinstance(item, dict):
            out.append(translate_finding(item, card.lang))
        else:
            out.append(("", str(item), ""))
    return out


_DATA_SOURCE = {"synthetic": ("synthetic", "mô phỏng")}
_PROV_LABELS = {
    "en": {
        "data": "Data",
        "dataset": "Dataset",
        "fingerprint": "data hash",
        "seed": "seed",
        "config": "config",
        "result": "result",
        "unsealed": "unsealed",
        "pack": "Pack",
        "to": " to ",
    },
    "vi": {
        "data": "Dữ liệu",
        "dataset": "Tập dữ liệu",
        "fingerprint": "mã băm dữ liệu",
        "seed": "seed",
        "config": "cấu hình",
        "result": "kết quả",
        "unsealed": "chưa niêm phong",
        "pack": "Gói dữ liệu",
        "to": " đến ",
    },
}


def _source_text(source: str, lang: str) -> str:
    """``synthetic(seed=7)`` as ``synthetic, seed 7`` (vi ``mô phỏng, seed 7``)."""
    name, _, rest = source.partition("(")
    if rest.endswith(")") and rest.startswith("seed="):
        seed = rest[len("seed=") : -1]
        word = _DATA_SOURCE.get(name, (name, name))[0 if lang == "en" else 1]
        return f"{word}, seed {seed}"
    return source


def _prov_items(card: ResearchCard) -> list[str]:
    """The provenance as a short human line: data, period, version, config and result hash
    (every hash cut to 12 characters)."""
    p, lang = card.provenance, card.lang
    lab = _PROV_LABELS[lang]
    items: list[str] = []
    data = p.get("data")
    period = p.get("period")
    if isinstance(data, dict):
        source = data.get("source")
        if source:
            items.append(f"{lab['data']}: {_source_text(str(source), lang)}")
        period = data.get("period") or period
        if data.get("fingerprint"):
            items.append(f"{lab['fingerprint']} {str(data['fingerprint'])[:12]}")
    elif data:
        items.append(f"{lab['data']}: {data}")
    if p.get("dataset"):
        items.append(f"{lab['dataset']}: {p['dataset']}")
    if period:
        items.append(str(period).replace(" to ", lab["to"]))
    seeded = isinstance(data, dict) and "seed=" in str(data.get("source", ""))
    if p.get("seed") not in (None, "") and not seeded:
        items.append(f"{lab['seed']} {p['seed']}")
    if p.get("code_version"):
        items.append(f"VietQuant {p['code_version']}")
    if p.get("pack"):
        items.append(f"{lab['pack']}: {p['pack']}")
    if p.get("config_hash"):
        items.append(f"{lab['config']} {str(p['config_hash'])[:12]}")
    if card.result_sha256:
        items.append(f"{lab['result']} {card.result_sha256[:12]}")
    else:
        items.append(lab["unsealed"])
    return items


def _cost_rows(card: ResearchCard) -> list[tuple[str, str]]:
    w, c, lang = _words(card), card.cost, card.lang
    # Display the same millisecond precision as the embedded JSON, including at
    # half-centisecond boundaries where a second rounding can change the text.
    sec = Metric("s", "s", 0.0, "number", 3)
    return [
        (w["wall"], f"{format_metric(replace(sec, value=c.wall_s), lang)} {w['seconds']}"),
        (w["cpu"], f"{format_metric(replace(sec, value=c.cpu_s), lang)} {w['seconds']}"),
        (w["trial_count"], format_metric(Metric("t", "t", c.trials, "int"), lang)),
        (w["tokens"], format_metric(Metric("k", "k", c.llm_tokens, "int"), lang)),
    ]


def _embed(card: ResearchCard) -> str:
    return json.dumps(card.to_dict(), ensure_ascii=False, sort_keys=True)


def to_markdown(card: ResearchCard) -> str:
    """Markdown with the card JSON embedded at the end (round-trips through ``load_card``)."""
    card = card if card.card_sha256 else card.sealed()
    w = _words(card)
    lines = [f"# {card.title}", "", f"**{card.claim}**", ""]
    lines.append(
        f"{w['verdict']}: {w[card.verdict]}{_eligibility_suffix(card)} · "
        + " · ".join(_prov_items(card))
    )
    rule = _decision_rule(card)
    if rule:
        lines += ["", f"**{w['rule']}**: {rule}"]
    lines += ["", f"**{w['question']}**: {card.question}"]
    if card.hypothesis:
        lines.append(f"**{w['hypothesis']}**: {card.hypothesis}")
    if card.metrics:
        lines += ["", f"## {w['metrics']}", "", "| | |", "|---|---:|"]
        for m in card.metrics:
            lines.append(f"| {_label_with_context(m)} | {format_metric(m, card.lang)} |")
    rows = _evidence_rows(card)
    findings = _findings(card)
    if rows or findings:
        lines += ["", f"## {w['evidence']}", ""]
        lines += [f"- {k}: {v}" for k, v in rows]
        if findings:
            lines.append(f"- {w['findings']}:")
            for sev, title, fix in findings:
                lines.append(
                    f"  - {sev + ': ' if sev else ''}{title}" + (f" — {fix}" if fix else "")
                )
    if card.limits:
        lines += ["", f"## {w['limits']}", ""] + [f"- {x}" for x in card.limits]
    if card.sources:
        lines += ["", f"## {w['sources']}", ""]
        for s in card.sources:
            name = s.get("name") or s.get("title") or s.get("id", "")
            url = s.get("url", "")
            lines.append(f"- [{name}]({url})" if url else f"- {name}")
    lines += ["", f"## {w['cost']}", ""]
    lines += [f"- {label}: {value}" for label, value in _cost_rows(card)]
    command = card.provenance.get("command")
    if command:
        lines += ["", f"## {_command_heading(card, command)}", "", "```bash", str(command), "```"]
    lines += ["", f"_{w['disclaimer']}_", ""]
    payload = _embed(card).replace("-->", "--\\>")
    lines += ["<!-- vietquant-card", payload, "-->", ""]
    return "\n".join(lines)


_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text);
  font: var(--fs-md)/var(--lh-text) var(--font-ui); -webkit-font-smoothing: antialiased; }
main { max-width: 880px; margin: 0 auto; padding: var(--sp-6) var(--sp-5) var(--sp-7); }
h1 { margin: 0; font-size: var(--fs-xl); font-weight: 600; line-height: var(--lh-title);
  text-wrap: balance; }
h2 { margin: var(--sp-6) 0 var(--sp-3); font-size: var(--fs-lg); font-weight: 600;
  line-height: var(--lh-title); }
.claim { margin: var(--sp-3) 0 0; font-size: var(--fs-2xl); line-height: var(--lh-title);
  font-weight: 500; text-wrap: balance; font-variant-numeric: tabular-nums; }
.prov { margin: var(--sp-3) 0 0; padding: 0; list-style: none; display: flex; flex-wrap: wrap;
  gap: var(--sp-1) var(--sp-4); font: var(--fs-xs)/var(--lh-text) var(--font-mono);
  color: var(--text-3); }
.prov li { min-width: 0; overflow-wrap: anywhere; }
.verdict { display: inline-flex; align-items: center; gap: var(--sp-2); margin-top: var(--sp-4);
  padding: var(--sp-1) var(--sp-2); border: 1px solid var(--line); border-radius: var(--r-1);
  background: var(--surface); font-size: var(--fs-sm); color: var(--text-2); }
.verdict b { font-weight: 600; color: var(--text); }
.eligibility { font-size: var(--fs-sm); color: var(--text-2); }
.rule { margin: var(--sp-2) 0 0; max-width: 75ch; font-size: var(--fs-sm); color: var(--text-2);
  text-wrap: pretty; }
.rule b { font-weight: 600; color: var(--text); }
.dot { width: var(--sp-2); height: var(--sp-2); border-radius: 50%; background: var(--text-3); }
.v-supported .dot { background: var(--up); }
.v-not_supported .dot, .v-refused .dot { background: var(--down); }
.v-inconclusive .dot { background: var(--warn); }
.qa { margin: var(--sp-5) 0 0; display: grid; grid-template-columns: max-content 1fr;
  gap: var(--sp-2) var(--sp-4); }
.qa dt { color: var(--text-3); font-size: var(--fs-sm); }
.qa dd { margin: 0; max-width: 75ch; text-wrap: pretty; }
.heads { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: var(--sp-4) var(--sp-5); margin-top: var(--sp-5); padding: var(--sp-4) 0;
  border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.head .lab { font-size: var(--fs-sm); color: var(--text-2); }
.head .val { font-size: var(--fs-2xl); font-weight: 600; line-height: var(--lh-title);
  font-variant-numeric: tabular-nums; }
.head .ctx { font-size: var(--fs-xs); color: var(--text-3); }
.list { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 0 var(--sp-6); margin: 0; }
.row { display: flex; justify-content: space-between; gap: var(--sp-4);
  padding: var(--sp-2) 0; border-bottom: 1px solid var(--line); font-size: var(--fs-sm); }
.row dt { color: var(--text-2); min-width: 0; }
.row dd { margin: 0; min-width: 0; overflow-wrap: anywhere; text-align: right;
  font-variant-numeric: tabular-nums; }
.row.long { flex-direction: column; gap: var(--sp-1); }
.row.long dd { text-align: left; }
.sev { margin-right: var(--sp-2); font-weight: 600; }
.fix { display: block; color: var(--text-2); }
.eq { margin: 0; display: grid; grid-template-columns: auto minmax(0, 1fr);
  gap: var(--sp-1) var(--sp-2); font-size: var(--fs-xs); color: var(--text-3);
  font-variant-numeric: tabular-nums; }
.eq .y { display: flex; flex-direction: column; justify-content: space-between;
  text-align: right; }
.eq svg { display: block; width: 100%; height: calc(var(--sp-7) * 3); background: var(--surface);
  border: 1px solid var(--line); border-radius: var(--r-1); }
.eq .line { fill: none; stroke: var(--accent); stroke-width: 2; vector-effect: non-scaling-stroke;
  stroke-linejoin: round; }
.eq .base { stroke: var(--line-strong); stroke-width: 1; stroke-dasharray: 4 4;
  vector-effect: non-scaling-stroke; }
.eq .x { grid-column: 2; display: flex; justify-content: space-between; gap: var(--sp-3); }
ul.plain { margin: 0; padding-left: var(--sp-5); }
ul.plain li { margin: var(--sp-1) 0; max-width: 75ch; text-wrap: pretty; }
pre { margin: 0; padding: var(--sp-3); background: var(--sunken); border: 1px solid var(--line);
  border-radius: var(--r-2); white-space: pre-wrap; overflow-wrap: anywhere;
  font: var(--fs-sm)/var(--lh-text) var(--font-mono); }
a { color: var(--accent); }
a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.note { margin-top: var(--sp-6); font-size: var(--fs-xs); color: var(--text-3); }
@media (max-width: 480px) { main { padding: var(--sp-5) var(--sp-4); }
  .claim { font-size: var(--fs-xl); } .qa { grid-template-columns: 1fr; } }
"""


def _metric_html(m: Metric, lang: str) -> str:
    return escape(format_metric(m, lang))


_EQUITY_POINTS = 320  # at most this many points are drawn


def _equity_html(card: ResearchCard) -> str:
    """A small inline SVG of the card's equity series, or '' when it carries none.

    The line is drawn in the card's own tokens (both themes).  The axes are labelled with
    words in HTML (low and high on the left, first and last date below) so the text keeps its
    size at any width, and the picture has an accessible name that states the same numbers.
    """
    series = next(
        (
            a
            for a in card.artifacts
            if a.get("kind") == "series" and (a.get("role") == "equity" or a.get("id") == "equity")
        ),
        None,
    )
    points = series.get("points") if series else None
    if not isinstance(points, list) or len(points) < 2:
        return ""
    try:
        days = [str(p[0]) for p in points]
        values = [float(p[1]) for p in points]
    except (TypeError, ValueError, IndexError):
        return ""
    if not all(math.isfinite(v) for v in values):
        return ""
    w, lang, e = _words(card), card.lang, escape
    n = len(values)
    picked = decimate([values], _EQUITY_POINTS)  # the low and high in the label are drawn
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    width, height, pad = 600, 160, 4

    def y(v: float) -> str:
        return f"{pad + (hi - v) / span * (height - 2 * pad):.1f}"

    path = " ".join(
        f"{'M' if k == 0 else 'L'}{i / (n - 1) * width:.1f} {y(values[i])}"
        for k, i in enumerate(picked)
    )
    metric = Metric("v", "v", 0.0, "number", 1)

    def num(v: float) -> str:
        return format_metric(replace(metric, value=v), lang)

    name = str(series.get("name", "")) if series else ""
    label = (
        f"{w['equity']}{': ' + name if name else ''}. {days[0]} {num(values[0])}, "
        f"{days[-1]} {num(values[-1])}, {'thấp nhất' if lang == 'vi' else 'low'} {num(lo)}, "
        f"{'cao nhất' if lang == 'vi' else 'high'} {num(hi)}"
    )
    base = y(values[0])
    return (
        f'<h2>{e(w["equity"])}</h2><figure class="eq">'
        f'<div class="y" aria-hidden="true"><span>{num(hi)}</span><span>{num(lo)}</span></div>'
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" role="img" '
        f'aria-label="{e(label, quote=True)}">'
        f'<line class="base" x1="0" y1="{base}" x2="{width}" y2="{base}"/>'
        f'<path class="line" d="{path}"/></svg>'
        f'<div class="x" aria-hidden="true"><span>{e(days[0])}</span><span>{e(days[-1])}</span>'
        f"</div></figure>"
    )


def _row_html(label: str, value: str) -> str:
    long = " long" if len(value) > 60 else ""
    return f'<div class="row{long}"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>'


def _meta_description(card: ResearchCard) -> str:
    return cut(card.claim)


def _label_with_context(m: Metric) -> str:
    """``label (context)``, or ``label, context`` when the label already ends in parentheses."""
    if not m.context:
        return m.label
    return f"{m.label}, {m.context}" if m.label.endswith(")") else f"{m.label} ({m.context})"


def to_html(
    card: ResearchCard,
    *,
    head: str | None = None,
    nav: str = "",
    panel: str = "",
    extra_css: str = "",
) -> str:
    """One self-contained page following ``docs/design.md`` (both themes, no scripts run).

    ``head`` replaces the default ``<head>`` lines (title, description, favicon: see
    :func:`vietquant.card.page.head_tags`); ``nav`` is placed above the title, ``panel`` before
    the closing note and ``extra_css`` after the page styles.  The registry site uses these to
    add its navigation and badge panel.
    """
    card = card if card.card_sha256 else card.sealed()
    w = _words(card)
    e = escape
    if head is None:
        head = head_tags(
            lang=card.lang,
            title=f"{card.title} · VietQuant",
            description=_meta_description(card),
            docs=docs_links(),
        )
    parts = [
        "<!doctype html>",
        f'<html lang="{card.lang}"><head>{head}',
        f"<style>{tokens_css()}{_CSS}{NAV_CSS}{extra_css}</style></head><body><main>",
        nav,
        f"<h1>{e(card.title)}</h1>",
        f'<p class="claim">{e(card.claim)}</p>',
        '<ul class="prov">' + "".join(f"<li>{e(i)}</li>" for i in _prov_items(card)) + "</ul>",
        f'<div class="verdict v-{card.verdict}"><span class="dot" aria-hidden="true"></span>'
        f"{e(w['verdict'])}: <b>{e(w[card.verdict])}</b></div>",
        f'<span class="eligibility">{e(_eligibility_suffix(card))}</span>'
        if card.evidence.get("eligibility")
        else "",
    ]

    heads = card.headline
    if heads:
        parts.append('<section class="heads">')
        for m in heads:
            parts.append(
                f'<div class="head"><div class="lab">{e(m.label)}</div>'
                f'<div class="val">{_metric_html(m, card.lang)}</div>'
                f'<div class="ctx">{e(m.context)}</div></div>'
            )
        parts.append("</section>")
    parts.append(_equity_html(card))
    rule = _decision_rule(card)
    if rule:
        parts.append(f'<p class="rule"><b>{e(w["rule"])}:</b> {e(rule)}</p>')
    parts += [
        '<dl class="qa">',
        f"<dt>{e(w['question'])}</dt><dd>{e(card.question)}</dd>",
    ]
    if card.hypothesis:
        parts.append(f"<dt>{e(w['hypothesis'])}</dt><dd>{e(card.hypothesis)}</dd>")
    parts.append("</dl>")
    rest = [m for m in card.metrics if m not in heads]
    if rest:
        parts.append(f'<h2>{e(w["metrics"])}</h2><dl class="list">')
        for m in rest:
            label = _label_with_context(m)
            parts.append(_row_html(label, format_metric(m, card.lang)))
        parts.append("</dl>")
    rows = _evidence_rows(card)
    findings = _findings(card)
    if rows or findings:
        parts.append(f"<h2>{e(w['evidence'])}</h2>")
        if rows:
            parts.append('<dl class="list">')
            parts += [_row_html(k, v) for k, v in rows]
            parts.append("</dl>")
        if findings:
            parts.append(f'<h2>{e(w["findings"])}</h2><ul class="plain">')
            for sev, title, fix in findings:
                mark = f'<b class="sev">{e(sev)}</b>' if sev else ""
                tail = f'<span class="fix">{e(fix)}</span>' if fix else ""
                parts.append(f"<li>{mark}{e(title)}{tail}</li>")
            parts.append("</ul>")
    if card.limits:
        parts.append(f'<h2>{e(w["limits"])}</h2><ul class="plain">')
        parts += [f"<li>{e(x)}</li>" for x in card.limits]
        parts.append("</ul>")
    if card.sources:
        parts.append(f'<h2>{e(w["sources"])}</h2><ul class="plain">')
        for s in card.sources:
            url = str(s.get("url", ""))
            name = e(str(s.get("name") or s.get("title") or s.get("id") or url))
            if url.startswith(("https://", "http://")):
                parts.append(f'<li><a href="{e(url)}">{name}</a></li>')
            else:
                parts.append(f"<li>{name}</li>")
        parts.append("</ul>")
    parts.append(f'<h2>{e(w["cost"])}</h2><dl class="list">')
    parts += [_row_html(label, value) for label, value in _cost_rows(card)]
    parts.append("</dl>")
    command = card.provenance.get("command")
    if command:
        parts.append(f"<h2>{e(_command_heading(card, command))}</h2><pre>{e(str(command))}</pre>")
    parts.append(panel)
    parts.append(
        f'<p class="note">{e(w["disclaimer"])} {e(w["card"])} {e(card.card_sha256[:12])} · '
        f"{e(w['result'])} {e(card.result_sha256[:12])}</p>"
    )
    payload = _embed(card).replace("</", "<\\/")
    parts.append(f'<script type="application/vnd.vietquant.card+json">{payload}</script>')
    parts.append("</main></body></html>\n")
    return "\n".join(p for p in parts if p)
