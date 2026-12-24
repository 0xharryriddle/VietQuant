"""Turn the results of other VietQuant commands into Research Cards.

``card_from_lab_payload`` (``lab backtest``), ``card_from_fund_report`` (``fund run|demo``),
``card_from_video_bundle`` (``video export``) and ``card_from_training_build`` (``training
build``) describe a finished run: the verdict is ``descriptive`` (no hypothesis was tested), the
claim is one sentence made of computed numbers only, and the provenance holds the data
fingerprint, the exact command and, for backtests, the lab config
(``provenance["config"]`` with ``data``, ``strategy``, ``account`` and ``costs``) so a paper
trading config can be rebuilt from the card.  Equity curves go to ``artifacts`` as
``{"kind": "series", ...}`` with dates, never wall-clock times.
"""

# ruff: noqa: E501  (bilingual claims and metric labels are kept on one line per sentence)

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from vietquant.card.meter import Meter
from vietquant.card.model import CardError, Metric, ResearchCard
from vietquant.card.render import format_metric
from vietquant.core.payload import SIMULATION_WARNING

__all__ = [
    "card_from_fund_report",
    "card_from_lab_payload",
    "card_from_training_build",
    "card_from_video_bundle",
]

SERIES_POINTS = 260
_SEVERITY = {"high": "high", "warn": "medium", "medium": "medium", "info": "low", "low": "low"}


def _t(lang: str, vi: str, en: str) -> str:
    if lang not in ("vi", "en"):
        raise CardError("lang: vi or en")
    return vi if lang == "vi" else en


def _f(value: float | int | None, unit: str, decimals: int, lang: str) -> str:
    return format_metric(Metric("x", "x", value, unit, decimals), lang)


def _code_version() -> str:
    from vietquant.experiments.registry import code_version

    return code_version()


def _thin(count: int) -> list[int]:
    step = max(1, -(-count // SERIES_POINTS))
    idx = list(range(0, count, step))
    if idx and idx[-1] != count - 1:
        idx.append(count - 1)
    return idx


def _series(
    name: str, role: str, dates: Sequence[str], values: Sequence[float | None], source: str
) -> dict[str, Any] | None:
    pairs = [(d, v) for d, v in zip(dates, values, strict=True) if v is not None]
    if len(pairs) < 2 or pairs[0][1] == 0:
        return None
    base = pairs[0][1]
    points = [[pairs[i][0], round(100 * pairs[i][1] / base, 4)] for i in _thin(len(pairs))]
    return {"kind": "series", "id": role, "name": name, "unit": "index", "role": role,
            "source": source, "points": points}  # fmt: skip


def _iso_ms(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d")


def _findings(diagnostics: Mapping[str, Any] | None) -> list[dict[str, str]]:
    out = []
    for f in (diagnostics or {}).get("findings", [])[:6]:
        out.append(
            {
                "id": str(f.get("id", "finding")),
                "severity": _SEVERITY.get(str(f.get("severity")), "low"),
                "title": str(f.get("title", "")),
                "fix": str(f.get("fix", "")),
            }
        )
    return out


def _evidence(trials: int, n_obs: int, **extra: Any) -> dict[str, Any]:
    return {
        "trials": {"n": trials, "budget": None},
        "deflated_sharpe": None,
        "pbo": None,
        "lookahead_audit": "not_run",
        "lockbox": "not_used",
        "n_obs": n_obs,
        **extra,
    }


# ------------------------------------------------------------------------- lab


def card_from_lab_payload(
    payload: Mapping[str, Any],
    summary: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    command: str,
    data_fingerprint: str = "",
    inputs: Mapping[str, str] | None = None,
    lang: str = "en",
    meter: Meter | None = None,
) -> ResearchCard:
    """A ``backtest`` card from a lab run (``BacktestRun.payload`` and ``.summary``).

    ``inputs`` are the SHA-256 digests of the files the config reads besides its bars (a
    corporate-actions file, universe files), keyed like ``"corporate_actions.path"``; ``None``
    when the config also reads a file or store whose content is not identified.  They go to
    ``provenance.data.inputs``, so two runs on different action files never share provenance; a
    config that reads no such file has no ``inputs`` entry.
    The card keeps the first two run warnings after the standing simulation notice, which its
    first limit already states."""
    perf = summary["performance"]
    name = summary.get("strategy", {}).get("name", "strategy")
    series = payload.get("series", {})
    stamps = series.get("t", [])
    dates = [_iso_ms(t) for t in stamps]
    period = f"{dates[0]} to {dates[-1]}" if dates else ""
    cfg = copy.deepcopy(dict(config))
    cfg.setdefault("account", {})
    cfg.setdefault("costs", {})
    claim = _t(
        lang,
        f"Mô phỏng {name} trong {perf['periods']} phiên cho lợi suất {_f(perf['total_return'], 'pct', 1, lang)}, "
        f"tỷ lệ Sharpe {_f(perf['sharpe'], 'number', 2, lang)} và sụt giảm tối đa {_f(perf['max_drawdown'], 'pct', 1, lang)}.",
        f"The simulated {name} run over {perf['periods']} periods returned {_f(perf['total_return'], 'pct', 1, lang)} "
        f"with a Sharpe ratio of {_f(perf['sharpe'], 'number', 2, lang)} and a maximum drawdown of "
        f"{_f(perf['max_drawdown'], 'pct', 1, lang)}.",
    )
    sig = summary.get("significance", {})
    metrics = [
        Metric("total_return", _t(lang, "Lợi suất tổng", "Total return"), perf["total_return"], "pct", 1, period, True),
        Metric("sharpe", _t(lang, "Tỷ lệ Sharpe", "Sharpe ratio"), perf["sharpe"], "number", 2, "", True),
        Metric("max_drawdown", _t(lang, "Sụt giảm tối đa", "Maximum drawdown"), perf["max_drawdown"], "pct", 1, "", True),
        Metric("volatility", _t(lang, "Biến động hằng năm", "Annualised volatility"), perf["volatility"], "pct", 1, "", True),
        Metric("cagr", "CAGR", perf["cagr"], "pct", 1, ""),
        Metric("psr", _t(lang, "Xác suất Sharpe > 0 (PSR)", "Probabilistic Sharpe (PSR)"), sig.get("probabilistic_sharpe"), "pct", 0, ""),
        Metric("trades", _t(lang, "Số giao dịch", "Trades"), summary.get("trading", {}).get("trades"), "int", 0, ""),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), perf["periods"], "int", 0, ""),
    ]  # fmt: skip
    limits = [
        _t(
            lang,
            "Đây là mô phỏng trên dữ liệu đã cho, không phải kết quả giao dịch thật.",
            "This is a simulation on the data given, not a live trading result.",
        ),
        _t(
            lang,
            "Chỉ một cấu hình được chạy và không có kiểm định chống quá khớp; đừng đọc Sharpe như bằng chứng.",
            "One configuration was run and nothing corrects for overfitting; do not read the Sharpe ratio as evidence.",
        ),
        *[str(w) for w in summary.get("warnings", []) if w != SIMULATION_WARNING][:2],
    ]
    artifacts = []
    equity = _series(name, "equity", dates, series.get("equity", []), "backtest")
    if equity:
        artifacts.append(equity)
    bench = _series(
        _t(lang, "Chuẩn so sánh", "Benchmark"),
        "benchmark",
        dates,
        series.get("benchmark", []),
        "backtest",
    )
    if bench:
        artifacts.append(bench)
    meter = meter or Meter()
    card = ResearchCard(
        kind="backtest",
        title=str(payload.get("title") or f"{name} backtest"),
        question=str(payload.get("subtitle") or f"{name} backtest"),
        claim=claim,
        verdict="descriptive",
        lang=lang,
        metrics=tuple(metrics),
        evidence=_evidence(
            1,
            perf["periods"],
            psr=sig.get("probabilistic_sharpe"),
            findings=_findings(summary.get("diagnostics")),
        ),  # fmt: skip
        limits=tuple(limits),
        provenance={
            "data": {
                "source": str(payload.get("subtitle", "")),
                "fingerprint": data_fingerprint,
                "period": period,
                **(
                    {"inputs": None if inputs is None else dict(sorted(inputs.items()))}
                    if inputs is None or inputs
                    else {}
                ),
            },
            "config": cfg,
            "command": command,
            "code_version": _code_version(),
        },
        cost=meter.cost(trials=1),
        artifacts=tuple(artifacts),
        tags=("backtest", name),
    )
    return card.sealed()


# ------------------------------------------------------------------------- fund


def card_from_fund_report(
    report: Mapping[str, Any],
    *,
    command: str,
    spec: Mapping[str, Any] | None = None,
    lang: str = "en",
    meter: Meter | None = None,
) -> ResearchCard:
    """A ``fund`` card from ``FundReport.to_dict()``: net performance of a simulated fund."""
    net = report["performance"]["net"]
    meta = report["meta"]
    nav = report["nav"]
    pods = report.get("pods", [])
    period = f"{meta['start']} to {meta['end']}"
    title = str(report.get("title", "Simulated fund"))
    claim = _t(
        lang,
        f"Quỹ mô phỏng “{title}” với {len(pods)} pod có lợi suất ròng {_f(net['total_return'], 'pct', 1, lang)}, "
        f"tỷ lệ Sharpe ròng {_f(net['sharpe'], 'number', 2, lang)} và sụt giảm tối đa {_f(net['max_drawdown'], 'pct', 1, lang)} "
        f"trong giai đoạn {period}.",
        f"The simulated fund “{title}” with {len(pods)} pods returned {_f(net['total_return'], 'pct', 1, lang)} net, "
        f"with a net Sharpe ratio of {_f(net['sharpe'], 'number', 2, lang)} and a maximum drawdown of "
        f"{_f(net['max_drawdown'], 'pct', 1, lang)} over {period}.",
    )
    metrics = [
        Metric("net_return", _t(lang, "Lợi suất ròng", "Net return"), net["total_return"], "pct", 1, period, True),
        Metric("net_sharpe", _t(lang, "Sharpe ròng", "Net Sharpe"), net["sharpe"], "number", 2, "", True),
        Metric("max_drawdown", _t(lang, "Sụt giảm tối đa", "Maximum drawdown"), net["max_drawdown"], "pct", 1, "", True),
        Metric("net_volatility", _t(lang, "Biến động ròng", "Net volatility"), net["volatility"], "pct", 1, "", True),
        Metric("pods", "Pods", len(pods), "int", 0, ""),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), net["periods"], "int", 0, ""),
    ]  # fmt: skip
    path = nav_path = report.get("nav_path", [])
    del path
    artifacts = []
    equity = _series(
        title, "equity", [p["date"] for p in nav_path], [p.get("index") for p in nav_path], "fund"
    )
    if equity:
        artifacts.append(equity)
    limits = [
        _t(
            lang,
            "Quỹ và nhà đầu tư đều là mô phỏng trên dữ liệu tổng hợp; không phải dữ liệu hay kết quả thật.",
            "The fund and its investors are simulated on synthetic data; nothing here is real performance.",
        ),
        _t(
            lang,
            "Kết quả của nhiều pod được gộp: mỗi pod là một lần thử, nên Sharpe tổng hợp chưa được giảm phát.",
            "Several pods are combined: each pod is a trial, so the combined Sharpe ratio is not deflated.",
        ),
    ]
    prov: dict[str, Any] = {
        "data": {
            "source": str(meta.get("source", "synthetic")),
            "fingerprint": "",
            "period": period,
        },
        "seed": meta.get("seed"),
        "command": command,
        "code_version": _code_version(),
    }
    if spec is not None:
        prov["config"] = copy.deepcopy(dict(spec))
    del nav
    meter = meter or Meter()
    card = ResearchCard(
        kind="fund",
        title=title,
        question=title,
        claim=claim,
        verdict="descriptive",
        lang=lang,
        metrics=tuple(metrics),
        evidence=_evidence(len(pods), net["periods"]),
        limits=tuple(limits),
        provenance=prov,
        cost=meter.cost(trials=len(pods)),
        artifacts=tuple(artifacts),
        tags=("fund",),
    )
    return card.sealed()


# ------------------------------------------------------------------------- video


def card_from_video_bundle(
    manifest: Mapping[str, Any],
    *,
    command: str,
    lang: str | None = None,
    meter: Meter | None = None,
) -> ResearchCard:
    """A ``video`` card from the ``manifest.json`` of an exported bundle."""
    language: str = lang or manifest.get("lang", "en")
    video = manifest["video"]
    checks = manifest["checks"]
    title = str(manifest.get("title", "Video bundle"))
    claim = _t(
        language,
        f"Gói video “{title}” có {video['scenes']} cảnh, dài {_f(video['duration'], 'number', 1, language)} giây; "
        f"kiểm tra tự động thấy {checks['errors']} lỗi và {checks['warnings']} cảnh báo.",
        f"The video bundle “{title}” has {video['scenes']} scenes and runs {_f(video['duration'], 'number', 1, language)} s; "
        f"the automatic audit found {checks['errors']} error(s) and {checks['warnings']} warning(s).",
    )
    metrics = [
        Metric("scenes", _t(language, "Số cảnh", "Scenes"), video["scenes"], "int", 0, "", True),
        Metric("duration", _t(language, "Thời lượng", "Duration"), video["duration"], "number", 1, "s", True),
        Metric("errors", _t(language, "Lỗi kiểm tra", "Audit errors"), checks["errors"], "int", 0, "", True),
        Metric("warnings", _t(language, "Cảnh báo kiểm tra", "Audit warnings"), checks["warnings"], "int", 0, "", True),
        Metric("frames", _t(language, "Số khung hình tĩnh", "Still frames"), video["frames"], "int", 0, ""),
        Metric("files", _t(language, "Số tệp", "Files"), len(manifest.get("files", [])), "int", 0, ""),
    ]  # fmt: skip
    limits = [
        _t(
            language,
            "Thẻ này mô tả gói xuất ra, không kiểm chứng các số liệu trong video.",
            "This card describes the exported bundle; it does not verify the figures inside the video.",
        ),
        *[str(w) for w in manifest.get("warnings", [])[:3]],
    ]
    meter = meter or Meter()
    card = ResearchCard(
        kind="video",
        title=title,
        question=title,
        claim=claim,
        verdict="descriptive",
        lang=language,
        metrics=tuple(metrics),
        evidence=_evidence(0, 0),
        limits=tuple(limits),
        provenance={
            "data": {
                "source": "video storyboard",
                "fingerprint": manifest.get("storyboard_sha256", ""),
                "period": "",
            },
            "config_hash": manifest.get("storyboard_sha256", ""),
            "command": command,
            "code_version": _code_version(),
        },
        cost=meter.cost(),
        tags=("video",),
    )
    return card.sealed()


# ------------------------------------------------------------------------- training


def card_from_training_build(
    manifest: Mapping[str, Any],
    *,
    command: str,
    lang: str = "en",
    meter: Meter | None = None,
) -> ResearchCard:
    """A ``training`` card from the ``manifest.json`` of a dataset build."""
    counts = manifest["counts"]
    totals = {fam: sum(split.values()) for fam, split in counts.items()}
    rows = sum(totals.values())
    name = str(manifest.get("name", "dataset"))
    claim = _t(
        lang,
        f"Bộ dữ liệu “{name}” gồm {_f(rows, 'int', 0, lang)} bản ghi trong {len(totals)} nhóm và {len(manifest.get('files', []))} tệp, "
        "được tạo xác định từ công thức đã ghi.",
        f"The dataset “{name}” holds {_f(rows, 'int', 0, lang)} records in {len(totals)} families across "
        f"{len(manifest.get('files', []))} files, generated deterministically from the recorded recipe.",
    )
    metrics = [Metric("records", _t(lang, "Tổng bản ghi", "Total records"), rows, "int", 0, "", True),
               Metric("families", _t(lang, "Số nhóm", "Families"), len(totals), "int", 0, "", True),
               Metric("files", _t(lang, "Số tệp", "Files"), len(manifest.get("files", [])), "int", 0, "", True)]  # fmt: skip
    for fam, total in sorted(totals.items()):
        metrics.append(Metric(f"rows_{fam}", fam, total, "int", 0, ""))
    limits = [
        _t(
            lang,
            "Dữ liệu huấn luyện được sinh tổng hợp; nó không chứng minh mô hình học tốt hơn.",
            "The training data is generated synthetically; it does not show that a model trained on it is better.",
        ),
    ]
    meter = meter or Meter()
    card = ResearchCard(
        kind="training",
        title=name,
        question=name,
        claim=claim,
        verdict="descriptive",
        lang=lang,
        metrics=tuple(metrics),
        evidence=_evidence(0, rows),
        limits=tuple(limits),
        provenance={
            "data": {
                "source": "training recipe",
                "fingerprint": manifest.get("recipe_sha256", ""),
                "period": "",
            },
            "config_hash": manifest.get("recipe_sha256", ""),
            "command": command,
            "code_version": manifest.get("code_version") or _code_version(),
        },
        cost=meter.cost(),
        tags=("training",),
    )
    return card.sealed()
