"""Merge evalbench result files into a leaderboard: JSON, Markdown and a self-contained HTML page.

Rows are runs, ranked by overall score (equal scores share a rank).  Only runs of the same
task-set hash that answered the same items are comparable; ``build_board`` refuses to mix others
unless asked.  The board holds no wall-clock value: equal result files give byte-identical output,
and the *date column is the date recorded in each result file*.

The HTML page follows ``docs/design.md``: the tokens of ``viz/assets/dashboard.css``, a run
statement, a mono provenance line, a table with right-aligned tabular numbers and sortable
headers, light and dark themes, no network and no dependency.  The only script sorts the table.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from html import escape
from importlib import resources
from typing import Any

from vietquant.bench.score import validate_result
from vietquant.bench.tasks import CATEGORIES, BenchError
from vietquant.card.page import NAV_CSS, cut, docs_links, head_tags, runner_label, top_nav
from vietquant.training.records import LANGS

__all__ = ["BOARD_SCHEMA", "build_board", "to_html", "to_json", "to_markdown"]

BOARD_SCHEMA = "vietquant.evalbench.leaderboard/1"

_WORDS = {
    "en": {
        "title": "Evalbench {version} leaderboard",
        "brand_title": "Evalbench {version} leaderboard · VietQuant",
        "statement": "{model} leads with {mean} (95% CI {lo} to {hi}) on {n}; {runs}.",
        "statement_tie": "{model} and {others} share the top score of {mean} on {n}; {runs}.",
        "run_one": "1 run compared",
        "run_many": "{n} runs compared",
        "other_one": "1 other run",
        "other_many": "{n} other runs",
        "item_one": "1 item",
        "item_many": "{n} items",
        "registry": "Research registry",
        "other_lang": "Tiếng Việt",
        "about": "Evalbench scores AI assistants on synthetic, templated quantitative-research "
        "items in Vietnamese and English; one piece of code graded every run below.",
        "docs_link": "How Evalbench works",
        "rank": "Rank",
        "model": "Model",
        "overall": "Overall",
        "overall_ci": "Overall, 95% CI",
        "ci": "95% CI",
        "items": "Items",
        "date": "Run date",
        "config": "Config",
        "vi": "Vietnamese",
        "en": "English",
        "table": "Leaderboard",
        "notes": "Reading this table",
        "missing": "{n} missing",
        "errors": "{n} failed",
        "sort": "Sort by {name}",
        "taskset": "task set {version}",
        "limits": (
            "Scores measure answers to synthetic, templated items graded by VietQuant code; they "
            "do not measure trading skill, and nothing here is investment advice.",
            "Intervals are 95% percentile bootstrap intervals that resample whole problems (a "
            "problem's Vietnamese and English versions together). Overlapping intervals mean the "
            "order is not established.",
            "Rows are runs, not models: the run date is the date written in each result file and "
            "the config hash identifies the settings of that run.",
            "Compare only runs of the same task-set hash over the same items. A run with missing "
            "or failed items scores them 0.",
        ),
        "category": {
            "quant": "Quant exercises",
            "methods": "Research methods",
            "traps": "Backtest traps",
            "vn_rules": "VN market rules",
        },
    },
    "vi": {
        "title": "Bảng xếp hạng Evalbench {version}",
        "brand_title": "Bảng xếp hạng Evalbench {version} · VietQuant",
        "statement": "{model} dẫn đầu với {mean} (khoảng tin cậy 95% từ {lo} đến {hi}) trên {n}; "
        "{runs}.",
        "statement_tie": "{model} và {others} cùng đạt điểm cao nhất {mean} trên {n}; {runs}.",
        "run_one": "đã so sánh 1 lượt chạy",
        "run_many": "đã so sánh {n} lượt chạy",
        "other_one": "1 lượt chạy khác",
        "other_many": "{n} lượt chạy khác",
        "item_one": "1 câu",
        "item_many": "{n} câu",
        "registry": "Kho nghiên cứu",
        "other_lang": "English",
        "about": "Evalbench chấm điểm các trợ lý AI trên các câu hỏi định lượng mô phỏng theo "
        "mẫu, bằng tiếng Việt và tiếng Anh; cùng một đoạn mã chấm mọi lượt chạy bên dưới.",
        "docs_link": "Cách Evalbench hoạt động",
        "rank": "Hạng",
        "model": "Mô hình",
        "overall": "Tổng",
        "overall_ci": "Tổng, khoảng tin cậy 95%",
        "ci": "Khoảng tin cậy 95%",
        "items": "Số câu",
        "date": "Ngày chạy",
        "config": "Cấu hình",
        "vi": "Tiếng Việt",
        "en": "Tiếng Anh",
        "table": "Bảng xếp hạng",
        "notes": "Cách đọc bảng",
        "missing": "thiếu {n}",
        "errors": "lỗi {n}",
        "sort": "Sắp xếp theo {name}",
        "taskset": "bộ câu hỏi {version}",
        "limits": (
            "Điểm đo câu trả lời cho các câu hỏi mô phỏng theo mẫu, được chấm bằng mã VietQuant; "
            "không đo kỹ năng giao dịch và không phải khuyến nghị đầu tư.",
            "Khoảng tin cậy là khoảng bootstrap phân vị 95%, lấy mẫu lại theo từng bài toán (bản "
            "tiếng Việt và tiếng Anh của một bài toán đi cùng nhau). Hai khoảng chồng lên nhau "
            "nghĩa là thứ tự chưa được xác lập.",
            "Mỗi hàng là một lượt chạy, không phải một mô hình: ngày chạy là ngày ghi trong tệp "
            "kết quả và mã băm cấu hình xác định thiết lập của lượt chạy đó.",
            "Chỉ so các lượt chạy có cùng mã băm bộ câu hỏi và cùng các câu. Câu thiếu hoặc lỗi "
            "bị chấm 0.",
        ),
        "category": {
            "quant": "Bài tập định lượng",
            "methods": "Phương pháp nghiên cứu",
            "traps": "Bẫy backtest",
            "vn_rules": "Quy tắc thị trường VN",
        },
    },
}


def build_board(
    results: Sequence[Mapping[str, Any]], *, allow_mixed: bool = False
) -> dict[str, Any]:
    """The leaderboard document for ``results`` (already loaded result documents)."""
    if not results:
        raise BenchError("no result files to merge")
    checked = [validate_result(dict(r), f"result {i + 1}") for i, r in enumerate(results)]
    first = checked[0]["task_set"]
    for i, r in enumerate(checked[1:], 2):
        ts = r["task_set"]
        if not allow_mixed and (
            ts["version"] != first["version"]
            or ts["sha256"] != first["sha256"]
            or ts["subset_sha256"] != first["subset_sha256"]
        ):
            raise BenchError(
                f"result {i} ({r['model']}) answered a different task set or subset than "
                f"result 1 ({checked[0]['model']}); scores are not comparable "
                "(pass --allow-mixed to merge anyway)"
            )
    ordered = sorted(
        checked,
        key=lambda r: (
            -round(r["scores"]["overall"]["mean"], 6),
            -r["scores"]["overall"]["n"],
            r["model"],
            r["config_hash"],
        ),
    )
    rows: list[dict[str, Any]] = []
    rank, previous = 0, None
    for position, r in enumerate(ordered, 1):
        mean = round(r["scores"]["overall"]["mean"], 6)
        if mean != previous:
            rank, previous = position, mean
        rows.append(
            {
                "rank": rank,
                "model": r["model"],
                "runner": r["runner"],
                "overall": r["scores"]["overall"],
                "by_category": r["scores"]["by_category"],
                "by_language": r["scores"]["by_language"],
                "n": r["scores"]["overall"]["n"],
                "answered": r["answered"],
                "missing": r["missing"],
                "errors": len(r["errors"]),
                "date": r["date"],
                "config_hash": r["config_hash"],
                "task_set_sha256": r["task_set"]["sha256"],
            }
        )
    versions = sorted({r["task_set"]["version"] for r in checked})
    shas = sorted({r["task_set"]["sha256"] for r in checked})
    return {
        "schema": BOARD_SCHEMA,
        "task_set": {
            "version": versions[0] if len(versions) == 1 else "mixed",
            "sha256": shas[0] if len(shas) == 1 else "mixed",
            "n": first["n"] if not allow_mixed else None,
        },
        "categories": [c for c in CATEGORIES if any(c in row["by_category"] for row in rows)],
        "rows": rows,
    }


def to_json(board: Mapping[str, Any]) -> str:
    return json.dumps(board, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _pct_lang(value: float, lang: str) -> str:
    text = _pct(value)
    return text.replace(".", ",") if lang == "vi" else text


def _flags(row: Mapping[str, Any], lang: str) -> str:
    w = _WORDS[lang]
    parts = []
    if row["missing"]:
        parts.append(w["missing"].format(n=row["missing"]))
    if row["errors"]:
        parts.append(w["errors"].format(n=row["errors"]))
    return ", ".join(parts)


def _count(lang: str, kind: str, n: int) -> str:
    """``n`` runs, other runs or items with the singular where it is 1."""
    w = _WORDS[lang]
    return w[f"{kind}_one"] if n == 1 else w[f"{kind}_many"].format(n=n)


def _statement(board: Mapping[str, Any], lang: str) -> str:
    rows = board["rows"]
    top = rows[0]
    tied = [r for r in rows if r["rank"] == 1]
    w = _WORDS[lang]
    overall = top["overall"]
    if len(tied) == 1:
        return w["statement"].format(
            model=top["model"],
            mean=_pct_lang(overall["mean"], lang),
            lo=_pct_lang(overall["ci_low"], lang),
            hi=_pct_lang(overall["ci_high"], lang),
            n=_count(lang, "item", top["n"]),
            runs=_count(lang, "run", len(rows)),
        )
    return w["statement_tie"].format(
        model=top["model"],
        others=_count(lang, "other", len(tied) - 1),
        mean=_pct_lang(overall["mean"], lang),
        n=_count(lang, "item", top["n"]),
        runs=_count(lang, "run", len(rows)),
    )


def _version(board: Mapping[str, Any]) -> str:
    return str(board["task_set"]["version"])


def _short(sha: str) -> str:
    return sha[:12]


def to_markdown(board: Mapping[str, Any], *, lang: str = "en") -> str:
    """The leaderboard as a Markdown table with a run statement and the reading notes."""
    if lang not in _WORDS:
        raise BenchError(f"lang must be one of {', '.join(_WORDS)}, got {lang!r}")
    w = _WORDS[lang]
    cats = board["categories"]
    head = [w["rank"], w["model"], w["overall"], w["ci"]]
    head += [w["category"][c] for c in cats] + [w[x] for x in ("vi", "en")]
    head += [w["items"], w["date"], w["config"]]
    ts = board["task_set"]
    lines = [
        f"# {w['title'].format(version=_version(board))}",
        "",
        _statement(board, lang),
        "",
        f"`{w['taskset'].format(version=ts['version'])} · sha256 {_short(ts['sha256'])}`",
        "",
        "| " + " | ".join(head) + " |",
        "|"
        + "|".join(
            ["---:", "---", "---:", "---:"] + ["---:"] * (len(cats) + 2) + ["---:", "---", "---"]
        )
        + "|",
    ]
    for row in board["rows"]:
        flag = _flags(row, lang)
        model = row["model"] + (f" ({flag})" if flag else "")
        o = row["overall"]
        cells = [
            str(row["rank"]),
            model.replace("|", "\\|"),
            _pct_lang(o["mean"], lang),
            f"{_pct_lang(o['ci_low'], lang)} – {_pct_lang(o['ci_high'], lang)}",
        ]
        cells += [
            _pct_lang(row["by_category"][c]["mean"], lang) if c in row["by_category"] else "—"
            for c in cats
        ]
        cells += [
            _pct_lang(row["by_language"][x]["mean"], lang) if x in row["by_language"] else "—"
            for x in LANGS
        ]
        cells += [str(row["n"]), row["date"], f"`{_short(row['config_hash'])}`"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"## {w['notes']}", ""] + [f"- {text}" for text in w["limits"]] + [""]
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _tokens_css() -> str:
    css = resources.files("vietquant.viz").joinpath("assets/dashboard.css").read_text("utf-8")
    return css[: css.index("/* ---- end of tokens ---- */")]


_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text);
  font: var(--fs-md)/var(--lh-text) var(--font-ui); -webkit-font-smoothing: antialiased; }
main { max-width: calc(var(--sp-7) * 28); margin: 0 auto;
  padding: var(--sp-6) var(--sp-5) var(--sp-7); }
h1 { margin: 0; font-size: var(--fs-xl); font-weight: 600; line-height: var(--lh-title);
  text-wrap: balance; }
h2 { margin: var(--sp-6) 0 var(--sp-3); font-size: var(--fs-lg); font-weight: 600;
  line-height: var(--lh-title); }
.statement { margin: var(--sp-3) 0 0; max-width: 75ch; font-size: var(--fs-lg);
  line-height: var(--lh-text); text-wrap: pretty; font-variant-numeric: tabular-nums; }
.prov { margin: var(--sp-3) 0 0; padding: 0; list-style: none; display: flex; flex-wrap: wrap;
  gap: var(--sp-1) var(--sp-4); font: var(--fs-xs)/var(--lh-text) var(--font-mono);
  color: var(--text-3); }
.about { margin: var(--sp-3) 0 0; max-width: 75ch; font-size: var(--fs-sm); color: var(--text-2);
  text-wrap: pretty; }
a { color: var(--accent); }
a:hover { color: var(--accent-hover); }
a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.table-wrap { margin-top: var(--sp-5); overflow-x: auto; background: var(--surface);
  border: 1px solid var(--line); border-radius: var(--r-2); }
.table-wrap:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: var(--fs-sm);
  font-variant-numeric: tabular-nums; }
th { position: sticky; top: 0; background: var(--sunken); color: var(--text-2); font-weight: 500;
  text-align: left; padding: 0; border-bottom: 1px solid var(--line-strong);
  vertical-align: bottom; }
th.num, td.num { text-align: right; }
th button { all: unset; box-sizing: border-box; display: flex; align-items: flex-end;
  gap: var(--sp-1); width: 100%; min-height: calc(var(--sp-5) + var(--sp-3));
  padding: var(--sp-2); cursor: pointer; color: inherit; font: inherit;
  line-height: var(--lh-title); }
th.num button { flex-direction: row-reverse; justify-content: flex-start; text-align: right; }
th button:hover { background: var(--line); }
th button:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
th .dir { display: inline-block; min-width: var(--sp-3); color: var(--text); }
td { padding: var(--sp-2); border-bottom: 1px solid var(--line); white-space: nowrap;
  vertical-align: baseline; }
tbody tr:last-child td { border-bottom: 0; }
td.model { white-space: normal; min-width: calc(var(--sp-7) * 3);
  max-width: calc(var(--sp-7) * 5); }
td.model .runner { display: block; color: var(--text-3); font-size: var(--fs-xs); }
td.model .flag { display: block; color: var(--warn); font-size: var(--fs-xs); }
td .best { font-weight: 600; }
td .score { display: block; }
td.mono { font-family: var(--font-mono); font-size: var(--fs-xs); color: var(--text-3); }
.interval { display: inline-flex; flex-direction: column; align-items: flex-end;
  gap: var(--sp-1); margin-top: var(--sp-1); }
.interval .ci { color: var(--text-3); font-size: var(--fs-xs); }
.track { position: relative; display: block; width: calc(var(--sp-7) * 2);
  height: var(--sp-2); background: var(--line); border-radius: var(--r-1); overflow: hidden; }
.track i { position: absolute; top: 0; bottom: 0; background: var(--text-3); }
.track b { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px;
  background: var(--text); }
.sticky { position: sticky; left: 0; background: var(--surface); }
th.sticky { background: var(--sunken); z-index: 1; }
ul.plain { margin: 0; padding-left: var(--sp-5); }
ul.plain li { margin: var(--sp-1) 0; max-width: 75ch; text-wrap: pretty; }
@media (max-width: 480px) {
  main { padding: var(--sp-5) var(--sp-4); }
  .statement { font-size: var(--fs-md); }
  td.model { min-width: calc(var(--sp-7) * 3); }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

_SCRIPT = """
(function () {
  var table = document.querySelector("table");
  var heads = table.querySelectorAll("th");
  var body = table.tBodies[0];
  function value(row, col, kind) {
    var cell = row.cells[col];
    var raw = cell.getAttribute("data-v");
    return kind === "num" ? parseFloat(raw) : raw.toLowerCase();
  }
  heads.forEach(function (th, col) {
    var button = th.querySelector("button");
    button.addEventListener("click", function () {
      var kind = th.getAttribute("data-kind");
      var next = th.getAttribute("aria-sort") === "descending" ? "ascending" : "descending";
      if (kind === "text" && !th.getAttribute("aria-sort")) next = "ascending";
      heads.forEach(function (h) {
        h.removeAttribute("aria-sort");
        h.querySelector(".dir").textContent = "";
      });
      th.setAttribute("aria-sort", next);
      th.querySelector(".dir").textContent = next === "ascending" ? "\\u25B2" : "\\u25BC";
      var rows = Array.prototype.slice.call(body.rows);
      var sign = next === "ascending" ? 1 : -1;
      rows.sort(function (a, b) {
        var x = value(a, col, kind), y = value(b, col, kind);
        if (x < y) return -sign;
        if (x > y) return sign;
        return a.rowIndex - b.rowIndex;
      });
      rows.forEach(function (r) { body.appendChild(r); });
    });
  });
})();
"""


def _interval(o: Mapping[str, Any], lang: str) -> str:
    lo, hi, mean = o["ci_low"] * 100, o["ci_high"] * 100, o["mean"] * 100
    return (
        f'<span class="interval"><span class="track" aria-hidden="true">'
        f'<i style="left:{lo:.2f}%;width:{max(hi - lo, 0.5):.2f}%"></i>'
        f'<b style="left:{mean:.2f}%"></b></span>'
        f'<span class="ci">{_pct_lang(o["ci_low"], lang)} – {_pct_lang(o["ci_high"], lang)}</span>'
        "</span>"
    )


def to_html(
    board: Mapping[str, Any],
    *,
    lang: str = "en",
    base_url: str | None = None,
    docs_url: str | None = None,
    registry_url: str | None = None,
) -> str:
    """One self-contained page following ``docs/design.md``; the only script sorts the table.

    The page carries the VietQuant top navigation, a meta description and a favicon.
    ``base_url`` is the absolute URL of the directory the English page (``index.html``) is
    published in; it adds canonical, ``hreflang`` and ``og:url`` links (the Vietnamese page is
    ``vi.html`` beside it) and points the brand link and the favicon at the VietQuant docs.
    ``docs_url`` overrides the docs location, and ``registry_url`` adds a link to the research
    registry (absolute, or relative to this page).
    """
    if lang not in _WORDS:
        raise BenchError(f"lang must be one of {', '.join(_WORDS)}, got {lang!r}")
    w = _WORDS[lang]
    e = escape
    cats = board["categories"]
    rows = board["rows"]
    ts = board["task_set"]
    title = w["title"].format(version=_version(board))
    docs = docs_links(base_url, docs_url)
    base = None if base_url is None else base_url.rstrip("/") + "/"
    # (header text, kind, numeric?) per column
    columns: list[tuple[str, str]] = [(w["rank"], "num"), (w["model"], "text")]
    columns += [(w["overall_ci"], "num")]
    columns += [(w["category"][c], "num") for c in cats]
    columns += [(w["vi"], "num"), (w["en"], "num")]
    columns += [(w["items"], "num"), (w["date"], "text"), (w["config"], "text")]

    def top(values: list[float]) -> float:
        """The best value of a column, or -1 (nothing is marked) when all runs tie."""
        return max(values) if len(set(values)) > 1 else -1.0

    best_overall = top([r["overall"]["mean"] for r in rows])
    best_cat = {
        c: top([r["by_category"][c]["mean"] for r in rows if c in r["by_category"]]) for c in cats
    }
    best_lang = {
        x: top([r["by_language"][x]["mean"] for r in rows if x in r["by_language"]]) for x in LANGS
    }

    def score_cell(value: float | None, top: float) -> str:
        if value is None:
            return '<td class="num" data-v="-1">—</td>'
        text = _pct_lang(value, lang)
        mark = f'<span class="best">{text}</span>' if abs(value - top) < 1e-9 else text
        return f'<td class="num" data-v="{value:.6f}">{mark}</td>'

    def overall_cell(o: Mapping[str, Any], top: float) -> str:
        text = _pct_lang(o["mean"], lang)
        mark = f'<span class="best">{text}</span>' if abs(o["mean"] - top) < 1e-9 else text
        return (
            f'<td class="num" data-v="{o["mean"]:.6f}"><span class="score">{mark}</span>'
            f"{_interval(o, lang)}</td>"
        )

    head_cells = []
    for i, (name, kind) in enumerate(columns):
        classes = ["num"] if kind == "num" else []
        if i == 1:
            classes.append("sticky")
        sort = ' aria-sort="descending"' if i == 2 else ""
        head_cells.append(
            f'<th scope="col" class="{" ".join(classes)}" data-kind="{kind}"{sort}>'
            f'<button type="button" title="{e(w["sort"].format(name=name))}">'
            f'<span>{e(name)}</span><span class="dir" aria-hidden="true">'
            f"{'▼' if i == 2 else ''}</span></button></th>"
        )
    body = []
    for r in rows:
        o = r["overall"]
        flag = _flags(r, lang)
        model = (
            f'<td class="model sticky" data-v="{e(r["model"])}">{e(r["model"])}'
            f'<span class="runner">{e(runner_label(r["runner"], lang))}</span>'
            + (f'<span class="flag">{e(flag)}</span>' if flag else "")
            + "</td>"
        )
        cells = [
            f'<td class="num" data-v="{r["rank"]}">{r["rank"]}</td>',
            model,
            overall_cell(o, best_overall),
        ]
        cells += [
            score_cell(r["by_category"][c]["mean"] if c in r["by_category"] else None, best_cat[c])
            for c in cats
        ]
        cells += [
            score_cell(r["by_language"][x]["mean"] if x in r["by_language"] else None, best_lang[x])
            for x in LANGS
        ]
        cells += [
            f'<td class="num" data-v="{r["n"]}">{r["n"]}</td>',
            f'<td data-v="{e(r["date"])}">{e(r["date"])}</td>',
            f'<td class="mono" data-v="{e(r["config_hash"])}">{e(_short(r["config_hash"]))}</td>',
        ]
        body.append("<tr>" + "".join(cells) + "</tr>")
    prov = [
        w["taskset"].format(version=ts["version"]),
        f"sha256 {_short(str(ts['sha256']))}",
        _count(lang, "item", rows[0]["n"]),
        _count(lang, "run", len(rows)),
    ]
    limits = "".join(f"<li>{e(text)}</li>" for text in w["limits"])
    statement = _statement(board, lang)
    alternates = () if base is None else (("en", base), ("vi", base + "vi.html"))
    head = head_tags(
        lang=lang,
        title=w["brand_title"].format(version=_version(board)),
        description=cut(statement),
        docs=docs,
        canonical=None if base is None else base + ("vi.html" if lang == "vi" else ""),
        alternates=alternates,
    )
    links = []
    if registry_url:
        links.append((w["registry"], registry_url, None))
    other = "en" if lang == "vi" else "vi"
    links.append((w["other_lang"], "./" if lang == "vi" else "vi.html", other))
    nav = top_nav(docs=docs, trail=((title, None),), links=tuple(links))
    about = (
        f'{e(w["about"])} <a href="{e(docs.page("evalbench"), quote=True)}">{e(w["docs_link"])}</a>'
    )
    if registry_url:
        about += f' · <a href="{e(registry_url, quote=True)}">{e(w["registry"])}</a>'
    return "\n".join(
        [
            "<!doctype html>",
            f'<html lang="{lang}"><head>{head}',
            f"<style>{_tokens_css()}{_CSS}{NAV_CSS}</style></head><body><main>",
            nav,
            f"<h1>{e(title)}</h1>",
            f'<p class="statement">{e(statement)}</p>',
            '<ul class="prov">' + "".join(f"<li>{e(p)}</li>" for p in prov) + "</ul>",
            f'<p class="about">{about}</p>',
            f'<div class="table-wrap" role="region" aria-label="{e(w["table"])}" tabindex="0">',
            "<table><thead><tr>" + "".join(head_cells) + "</tr></thead>",
            "<tbody>" + "".join(body) + "</tbody></table></div>",
            f'<h2>{e(w["notes"])}</h2><ul class="plain">{limits}</ul>',
            f"<script>{_SCRIPT}</script>",
            "</main></body></html>",
            "",
        ]
    )
