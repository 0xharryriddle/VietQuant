"""Charts and TikTok carousel of a myth check (need the ``[studio]`` extra)."""

# ruff: noqa: E501  (bilingual post/article templates and fact labels read best unwrapped)
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vietquant.studio.carousel import TITLE_LIMIT, Carousel, Slide, finalize_caption, utf16_len
from vietquant.studio.facts import FactSheet
from vietquant.studio.myth.facts import _SHORT_VERDICT, _SYNTHETIC_PREFIX
from vietquant.studio.myth.run import MythResult
from vietquant.studio.textcheck import DISCLAIMER
from vietquant.studio.writer import render


def myth_charts(
    result: MythResult,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
) -> dict[str, bytes]:
    """PNG charts named ``<base>.<lang>`` (file ``charts/<base>.<lang>.png``): summary card, trade-return histogram with the
    universe outline, random-entry means with the observed mean, equity curves and yearly bars.

    Raises ``ImportError`` (naming the ``studio`` extra) when matplotlib is missing.
    """
    from vietquant.studio import formats
    from vietquant.studio.charts import ChartMeta, bar_chart, histogram, stat_card

    stats = result.stats
    out: dict[str, bytes] = {}
    nets = list(result.trades["net_return"]) if len(result.trades) else []
    daily = result.daily
    for lang in langs:
        vi = lang == "vi"
        meta = ChartMeta(
            lang=lang,
            as_of=sheet.as_of,
            source=str(sheet.provenance.get("source", "")),
            data_sha256=str(sheet.provenance.get("data_sha256", "")),
            brand=brand,
        )
        claim = result.myth.claim_vi if vi else result.myth.claim_en
        verdict = _SHORT_VERDICT[sheet.provenance["verdict"]][0 if vi else 1]

        def f(key: str, signed: bool = False, _lang: str = lang) -> str:
            return sheet.fmt(key, _lang, signed=signed)

        rows = [
            (
                "Lợi suất ròng TB/lệnh" if vi else "Mean net return/trade",
                f("mean_net", True),
            ),
            ("Vào ngẫu nhiên" if vi else "Random entries", f("random_mean", True)),
            ("p-value hoán vị" if vi else "Permutation p-value", f("p_value")),
            ("Số lệnh khớp" if vi else "Filled trades", f("fills")),
            ("Kết luận" if vi else "Verdict", verdict),
        ]
        out[f"summary.{lang}"] = stat_card(
            claim, rows, subtitle="Kiểm chứng huyền thoại" if vi else "Myth check", meta=meta
        )
        if nets:
            out[f"trades.{lang}"] = histogram(
                nets,
                title="Lợi suất ròng mỗi lệnh" if vi else "Net return per trade",
                subtitle=claim,
                meta=meta,
                markers={("Trung bình" if vi else "Mean"): stats["mean_net"]},
                reference=list(result.universe_returns) or None,
            )
        if result.random_means:
            out[f"random.{lang}"] = histogram(
                result.random_means,
                title="Vào lệnh ngẫu nhiên cùng ngày" if vi else "Random entries on the same days",
                subtitle=(
                    "Phân phối lợi suất trung bình; vạch là tín hiệu thật"
                    if vi
                    else "Distribution of the mean return; the marker is the real signal"
                ),
                meta=meta,
                markers={("Tín hiệu" if vi else "Signal"): stats["mean_net"]},
            )
        if len(daily):
            dates = list(daily["date"])
            sig_name = "Danh mục tín hiệu" if vi else "Signal portfolio"
            uni_name = "Toàn thị trường" if vi else "Universe"
            out[f"equity.{lang}"] = formats.annotated_line(
                _frame(sheet, lang, brand, **_equity_titles(sheet, lang)),
                {
                    sig_name: list(zip(dates, daily["portfolio_equity"], strict=True)),
                    uni_name: list(zip(dates, daily["universe_equity"], strict=True)),
                },
                highlight=sig_name,
                annotations=[
                    formats.Annotation(
                        sheet.value("equity_low_date"),
                        ("Đáy " if vi else "Low ") + sheet.fmt("equity_low", lang),
                    )
                ],
                value_kind="ratio",
                hlines=[1.0],
            )
        yearly = stats["yearly"]
        if yearly:
            out[f"yearly.{lang}"] = bar_chart(
                [str(y["year"]) for y in yearly],
                [y["mean_net"] for y in yearly],
                title="Lợi suất ròng trung bình theo năm" if vi else "Mean net return by year",
                subtitle=claim,
                meta=meta,
            )
    return out


# --------------------------------------------------------------------------- formats helpers

_KICKER = {"vi": "KIỂM CHỨNG", "en": "MYTH CHECK"}
_NOTE = {
    "vi": "Thống kê phương pháp, không phải khuyến nghị",
    "en": "Method and statistics, not a recommendation",
}
_SHORT_BELIEF = {
    "ceiling_follow_through": (("Tăng tiếp", "Keeps rising")),
    "floor_rebound": (("Bật lại", "Rebounds")),
    "golden_cross": (("Xu hướng tăng", "Uptrend")),
    "rsi_oversold": (("Hồi phục", "Rebounds")),
    "foreign_buy_streak": (("Giá tăng", "Price rises")),
    "volume_breakout": (("Chạy tiếp", "Runs further")),
}


def _frame(sheet: FactSheet, lang: str, brand: str, **kw: str) -> Any:
    from vietquant.studio.formats import Frame

    kicker = kw.pop("kicker", _KICKER[lang])
    if sheet.provenance.get("source") == "synthetic":
        kicker = f"{_SYNTHETIC_PREFIX[lang]}{kicker}".strip()
    return Frame(
        lang=lang,
        as_of=sheet.as_of,
        source=str(sheet.provenance.get("source") or "dataset"),
        data_sha256=str(sheet.provenance.get("data_sha256", "")),
        brand=brand,
        kicker=kicker,
        **kw,
    )


def _equity_titles(sheet: FactSheet, lang: str) -> dict[str, str]:
    template = (
        "Đường vốn: tín hiệu {equity_end}, thị trường {universe_end}"
        if lang == "vi"
        else "Signal equity {equity_end} versus universe {universe_end}"
    )
    return {
        "title": render(template, sheet, lang),
        "subtitle": (sheet.value("claim_vi") if lang == "vi" else sheet.value("claim_en")),
        "note": _NOTE[lang],
    }


# --------------------------------------------------------------------------- carousel

_DESIGN_HEAD = {"vi": ("Bước", "Quy tắc"), "en": ("Step", "Rule")}
_DESIGN_ROWS = {
    "vi": (
        ("Tín hiệu", "cuối phiên t"),
        ("Vào lệnh", "mở cửa t+1; mở ở trần thì không khớp"),
        ("Giữ", "{hold} phiên, tối thiểu {hold_min} (T+2)"),
        ("Chi phí", "{buy_cost} mua, {sell_cost} bán và thuế"),
        ("Mẫu", "{signals} tín hiệu, {fills} khớp"),
    ),
    "en": (
        ("Signal", "close of day t"),
        ("Entry", "open of t+1; unfilled if it opens at the ceiling"),
        ("Hold", "{hold} sessions, at least {hold_min} (T+2)"),
        ("Costs", "{buy_cost} to buy, {sell_cost} to sell with tax"),
        ("Sample", "{signals} signals, {fills} filled"),
    ),
}
_TITLES = {
    "vi": {
        "design": "Thử theo luật giao dịch thật của Việt Nam",
        "random": "So với vào lệnh ngẫu nhiên cùng ngày",
        "yearly": "Lợi suất ròng trung bình theo năm",
        "verdict": "Kết luận thống kê",
        "closing": "Cách đọc kết quả",
    },
    "en": {
        "design": "Tested under real Vietnamese trading rules",
        "random": "Versus random entries on the same days",
        "yearly": "Mean net return by year",
        "verdict": "Statistical verdict",
        "closing": "How to read the result",
    },
}
_CLOSING = {
    "vi": (
        "Tín hiệu cuối phiên, vào lệnh ở giá mở cửa phiên sau",
        "T+2: giữ tối thiểu {hold_min} phiên; nằm sàn thì lùi thoát",
        "Chi phí: {buy_cost} mua, {sell_cost} bán và thuế",
        "Đối chứng: {n_random} lần vào lệnh ngẫu nhiên cùng ngày",
        "Dữ liệu quá khứ, không nói trước tương lai",
    ),
    "en": (
        "Signal at the close, entry at the next session's open",
        "T+2: held at least {hold_min} sessions; a floor close rolls the exit",
        "Costs: {buy_cost} to buy, {sell_cost} to sell with tax",
        "Control: {n_random} random-entry draws on the same days",
        "Past data does not predict the future",
    ),
}
_VERDICT_TONE = {
    "supported": "up",
    "no_evidence": "neutral",
    "contradicted": "down",
    "insufficient": "neutral",
}
_TAGS = {
    "vi": ("#chungkhoan", "#kiemchung", "#dulieu"),
    "en": ("#stocks", "#mythbusting", "#data"),
}


def myth_carousel(
    result: MythResult, sheet: FactSheet, lang: str, *, brand: str = "VietQuant"
) -> Carousel:
    """TikTok carousel (1080x1920 JPEG): versus cover, design, versus random, equity, yearly
    table, verdict, closing; caption gated by :func:`vietquant.studio.carousel.finalize_caption`.

    Raises ``ImportError`` (naming the ``studio`` extra) when matplotlib is missing.
    """
    from vietquant.studio import formats

    if lang not in _TITLES:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    vi = lang == "vi"
    story = formats.STORY
    claim = str(sheet.value("claim_vi" if vi else "claim_en"))
    verdict_key = str(sheet.provenance["verdict"])
    short_verdict = _SHORT_VERDICT[verdict_key][0 if vi else 1]
    belief = _SHORT_BELIEF.get(result.myth.name, ("Có lãi", "Profitable"))[0 if vi else 1]

    def f(key: str, signed: bool = False) -> str:
        return sheet.fmt(key, lang, signed=signed)

    def joined(*parts: str) -> str:
        return "\n".join(p for p in parts if p)

    titles = _TITLES[lang]
    plan: list[tuple[str, dict[str, str], Any, str]] = []

    left = ("Niềm tin" if vi else "Belief", belief, claim)
    right = (
        "Dữ liệu" if vi else "Data",
        f("mean_net", True),
        "lợi suất ròng TB/lệnh sau chi phí" if vi else "mean net return per trade after costs",
    )
    plan.append(
        (
            "cover",
            {"title": claim, "subtitle": "", "note": _NOTE[lang]},
            lambda fr: formats.versus(
                fr, left=left, right=right, verdict=short_verdict, canvas=story, fmt="jpeg"
            ),
            joined(*left, *right, short_verdict),
        )
    )

    design_rows = [[a, render(b, sheet, lang)] for a, b in _DESIGN_ROWS[lang]]
    design_cols = [formats.Column(h, "text") for h in _DESIGN_HEAD[lang]]
    plan.append(
        (
            "design",
            {"title": titles["design"], "subtitle": "", "note": _NOTE[lang]},
            lambda fr: formats.table_card(fr, design_cols, design_rows, canvas=story, fmt="jpeg"),
            joined(*_DESIGN_HEAD[lang], *(c for row in design_rows for c in row)),
        )
    )

    rleft = ("Tín hiệu" if vi else "Signal", f("mean_net", True), "TB/lệnh" if vi else "mean/trade")
    rright = (
        "Vào ngẫu nhiên" if vi else "Random entries",
        f("random_mean", True),
        "cùng ngày, cùng số lệnh" if vi else "same days, same trade count",
    )
    rverdict = ("p-value hoán vị " if vi else "Permutation p-value ") + f("p_value")
    plan.append(
        (
            "random",
            {"title": titles["random"], "subtitle": "", "note": _NOTE[lang]},
            lambda fr: formats.versus(
                fr, left=rleft, right=rright, verdict=rverdict, canvas=story, fmt="jpeg"
            ),
            joined(*rleft, *rright, rverdict),
        )
    )

    daily = result.daily
    if len(daily):
        sig_name = "Danh mục tín hiệu" if vi else "Signal portfolio"
        uni_name = "Toàn thị trường" if vi else "Universe"
        dates = list(daily["date"])
        series = {
            sig_name: list(zip(dates, daily["portfolio_equity"], strict=True)),
            uni_name: list(zip(dates, daily["universe_equity"], strict=True)),
        }
        low = ("Đáy " if vi else "Low ") + f("equity_low")
        notes = [formats.Annotation(sheet.value("equity_low_date"), low)]
        plan.append(
            (
                "equity",
                _equity_titles(sheet, lang),
                lambda fr: formats.annotated_line(
                    fr,
                    series,
                    highlight=sig_name,
                    annotations=notes,
                    value_kind="ratio",
                    hlines=[1.0],
                    canvas=story,
                    fmt="jpeg",
                ),
                joined(sig_name, uni_name, low),
            )
        )

    years = int(sheet.value("years_total"))
    if years:
        head = (
            ("Năm", "Lệnh", "Ròng TB", "Vượt TT")
            if vi
            else ("Year", "Trades", "Net mean", "Excess")
        )
        ycols = [
            formats.Column(head[0], "text"),
            formats.Column(head[1], "int"),
            formats.Column(head[2], "pct", heat=True, decimals=2),
            formats.Column(head[3], "pct", heat=True, decimals=2),
        ]
        yrows = [
            [
                sheet.value(f"yr{n}_label"),
                sheet.value(f"yr{n}_trades"),
                sheet.value(f"yr{n}_mean"),
                sheet.value(f"yr{n}_excess"),
            ]
            for n in range(1, years + 1)
        ]
        ytext = [
            f"{sheet.fmt(f'yr{n}_label', lang)} {sheet.fmt(f'yr{n}_trades', lang)} "
            f"{sheet.fmt(f'yr{n}_mean', lang, signed=True)} "
            f"{sheet.fmt(f'yr{n}_excess', lang, signed=True)}"
            for n in range(1, years + 1)
        ]
        plan.append(
            (
                "yearly",
                {"title": titles["yearly"], "subtitle": claim, "note": _NOTE[lang]},
                lambda fr: formats.table_card(fr, ycols, yrows, canvas=story, fmt="jpeg"),
                joined(*head, *ytext),
            )
        )

    big = f("p_value")
    vcaption = f"p-value hoán vị; DSR {f('dsr')}" if vi else f"permutation p-value; DSR {f('dsr')}"
    verdict_text = str(sheet.value("verdict_vi" if vi else "verdict_en"))
    plan.append(
        (
            "verdict",
            {"title": verdict_text, "subtitle": "", "note": _NOTE[lang]},
            lambda fr: formats.cover(
                fr,
                big=big,
                big_caption=vcaption,
                tone=_VERDICT_TONE[verdict_key],
                canvas=story,
                fmt="jpeg",
            ),
            joined(big, vcaption),
        )
    )

    lines = [render(line, sheet, lang) for line in _CLOSING[lang]]
    plan.append(
        (
            "closing",
            {"title": titles["closing"], "subtitle": "", "note": ""},
            lambda fr: formats.closing(fr, lines=lines, canvas=story, fmt="jpeg"),
            joined(*lines, DISCLAIMER[lang]),
        )
    )

    slides: list[Slide] = []
    for i, (name, kw, draw, extra) in enumerate(plan, 1):
        frame = _frame(sheet, lang, brand, page=f"{i}/{len(plan)}", **kw)
        slides.append(
            Slide(
                name,
                draw(frame),
                joined(frame.kicker, frame.title, frame.subtitle, frame.note, extra),
            )
        )

    synthetic = sheet.provenance.get("source") == "synthetic"
    prefix = _SYNTHETIC_PREFIX[lang] if synthetic else ""
    head_vi, head_en = "Kiểm chứng: ", "Myth check: "
    candidates = [prefix + (head_vi if vi else head_en) + claim, prefix + claim, claim]
    title = next((c for c in candidates if utf16_len(c) <= TITLE_LIMIT), claim)
    body = [
        f"{'Kết luận' if vi else 'Verdict'}: {sheet.value('verdict_vi' if vi else 'verdict_en')}.",
        (
            f"{f('fills')} lệnh khớp, lợi suất ròng TB/lệnh {f('mean_net', True)}, vào ngẫu "
            f"nhiên {f('random_mean', True)}, p-value hoán vị {f('p_value')}."
            if vi
            else f"{f('fills')} filled trades, mean net return per trade {f('mean_net', True)}, "
            f"random entries {f('random_mean', True)}, permutation p-value {f('p_value')}."
        ),
        (
            "Tính theo T+2, chi phí và luật trần/sàn của Việt Nam."
            if vi
            else "Modelled with T+2, costs and Vietnam's ceiling/floor rules."
        ),
    ]
    if synthetic:
        body.insert(0, _SYNTHETIC_PREFIX[lang].strip())
    title, description = finalize_caption(title, " ".join(body), lang, sheet, hashtags=_TAGS[lang])
    return Carousel(lang, title, description, tuple(slides))


def myth_carousels(
    result: MythResult,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
) -> dict[str, Carousel]:
    """:func:`myth_carousel` for each language."""
    return {lang: myth_carousel(result, sheet, lang, brand=brand) for lang in langs}
