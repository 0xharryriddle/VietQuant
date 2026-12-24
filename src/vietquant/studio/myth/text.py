"""Bilingual posts and article of a myth check."""

# ruff: noqa: E501  (bilingual post/article templates and fact labels read best unwrapped)
from __future__ import annotations

from vietquant.studio.facts import FactSheet
from vietquant.studio.myth.facts import _CHARTS
from vietquant.studio.textcheck import SYNTHETIC_PREFIX
from vietquant.studio.writer import article_markdown, render

_POSTS: dict[str, list[str]] = {
    "vi": [
        "Kiểm chứng huyền thoại: “{claim_vi}”.\n\nThử trên {symbols} mã, {sessions} phiên theo "
        "luật giao dịch thực tế của Việt Nam. Kết quả ở dưới. "
        "[ảnh: summary (vi)]",
        "Cách thử: có tín hiệu cuối phiên thì vào lệnh ở giá mở cửa phiên sau. Nếu mở cửa đã "
        "ở giá trần thì tính là không khớp.",
        "Cổ phiếu về tài khoản theo T+2, nên giữ tối thiểu {hold_min} phiên (tính cả phiên vào "
        "lệnh). Ở đây giữ {hold} phiên rồi thoát ở giá đóng cửa; nằm sàn thì lùi sang phiên sau.",
        "Chi phí tính đủ: {buy_cost} khi mua, {sell_cost} khi bán (gồm thuế). {signals} tín "
        "hiệu: {fills} khớp ({fill_rate}), {unfilled} không khớp vì mở cửa ở trần, {dropped} bỏ vì quá gần cuối dữ liệu.",
        "Lợi suất ròng trung bình mỗi lệnh {mean_net:+}, trung vị {median_net:+}, tỷ lệ lệnh có "
        "lãi {hit_rate}. Khoảng tin cậy {ci_level}: {ci_low:+} đến {ci_high:+}. [ảnh: trades (vi)]",
        "So với vào lệnh ngẫu nhiên cùng ngày, cùng số lệnh ({n_random} lần): trung bình ngẫu "
        "nhiên {random_mean:+}. Chênh lệch {mean_excess:+}, p-value hoán vị {p_value}, "
        "t theo ngày {t_stat}. [ảnh: random (vi)]",
        "Còn nguyên văn niềm tin, tức đóng cửa phiên sau so với phiên tín hiệu? Trung bình "
        "{raw_mean:+}, {raw_hit} số mã tăng. Nhưng không giao dịch được: T+2 chặn việc bán ở phiên sau.",
        "Theo năm: {years_pos} trên {years_total} năm có lợi suất ròng trung bình dương. [ảnh: yearly (vi)]",
        "Kết luận thống kê: {verdict_vi}. Danh mục tín hiệu có Sharpe {sharpe} (thị trường "
        "{universe_sharpe}), PSR {psr}, DSR {dsr} (số giả thuyết đã thử: {n_trials}). [ảnh: equity (vi)]",
        "Giới hạn: tín hiệu chồng lấn nên mẫu độc lập ít hơn số lệnh; mô hình bỏ qua trượt giá "
        "và hàng chờ khớp; dữ liệu quá khứ không nói trước tương lai.",
    ],
    "en": [
        "Myth check: “{claim_en}”.\n\nTested on {symbols} stocks over {sessions} sessions "
        "under real Vietnamese trading rules. Results below. [image: summary (en)]",
        "Design: a signal at the close means entering at the next session's open. If that open "
        "is already at the ceiling the order counts as unfilled.",
        "Shares settle T+2, so every trade is held at least {hold_min} sessions (entry day "
        "included). Here: {hold} sessions, exit at the close; a close at the floor rolls to the "
        "next session.",
        "Full costs: {buy_cost} to buy, {sell_cost} to sell (tax included). {signals} signals: "
        "{fills} filled ({fill_rate}), {unfilled} unfilled (open at ceiling), {dropped} dropped (too close to data end).",
        "Mean net return per trade {mean_net:+}, median {median_net:+}, hit rate {hit_rate}. "
        "{ci_level} confidence interval: {ci_low:+} to {ci_high:+}. [image: trades (en)]",
        "Versus random entries on the same days, same number of trades ({n_random} draws): "
        "random mean {random_mean:+}. Gap {mean_excess:+}, permutation p-value {p_value}, "
        "date-clustered t {t_stat}. [image: random (en)]",
        "And the literal claim, next close versus the signal day's close? Mean {raw_mean:+}, "
        "{raw_hit} of signals rose. Not tradable: T+2 does not let you sell right away.",
        "By year: net return was positive in {years_pos} of {years_total} years. "
        "[image: yearly (en)]",
        "Statistical verdict: {verdict_en}. The signal portfolio has Sharpe {sharpe} (universe "
        "{universe_sharpe}), PSR {psr}, DSR {dsr} (hypotheses tested: {n_trials}). [image: equity (en)]",
        "Caveats: signals overlap, so independent samples are fewer than trades; the model "
        "ignores slippage and queue position; past data does not predict the future.",
    ],
}
_Q_POST = {
    "vi": "Hiệu chỉnh nhiều giả thuyết (Benjamini-Hochberg): q-value {q_value}.",
    "en": "Multiple-testing adjustment (Benjamini-Hochberg): q-value {q_value}.",
}
_CHART_MARK = ("[ảnh:", "[image:")


def _with_charts(sheet: FactSheet) -> bool:
    return bool(sheet.provenance.get("charts", True))


def myth_posts(sheet: FactSheet, lang: str) -> list[str]:
    """Template posts (unfinalized): claim, design, result, versus random, verdict, caveats."""
    if lang not in _POSTS:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    posts = [render(template, sheet, lang) for template in _POSTS[lang]]
    if "q_value" in sheet.facts:
        posts.insert(-1, render(_Q_POST[lang], sheet, lang))
    if not _with_charts(sheet):
        posts = [_strip_marker(p) for p in posts]
    if sheet.provenance.get("source") == "synthetic":
        posts[0] = SYNTHETIC_PREFIX[lang] + posts[0]
    return posts


_SYNTHETIC_SECTION = {
    "vi": (
        "Lưu ý về dữ liệu",
        "Dữ liệu trong bài là dữ liệu mô phỏng, không phải thị trường thật; kết quả chỉ minh họa "
        "phương pháp.",
    ),
    "en": (
        "Data notice",
        "The data in this article is synthetic, not the real market; results only illustrate the "
        "method.",
    ),
}


def _strip_marker(post: str) -> str:
    for mark in _CHART_MARK:
        if mark in post:
            post = post[: post.index(mark)]
    return post.rstrip()


_SECTIONS: dict[str, list[tuple[str, str]]] = {
    "vi": [
        ("Niềm tin cần kiểm chứng", "“{claim_vi}”. Bài này chỉ đo thống kê trên dữ liệu quá khứ."),
        (
            "Thiết kế phép thử",
            "Tín hiệu được xác định ở giá đóng cửa của một phiên, chỉ dùng dữ liệu đến hết phiên "
            "đó. Lệnh vào ở giá mở cửa phiên kế tiếp; nếu giá mở cửa đã bằng giá trần thì lệnh "
            "chờ mua không khớp và bị loại khỏi mẫu. Cổ phiếu về tài khoản theo T+2 nên mỗi lệnh "
            "giữ tối thiểu {hold_min} phiên tính cả phiên vào lệnh; ở đây giữ {hold} phiên và "
            "thoát ở giá đóng cửa. Nếu giá đóng cửa ngày thoát nằm sàn thì không bán được, lệnh "
            "thoát lùi sang phiên sau. Chi phí: {buy_cost} chiều mua, {sell_cost} chiều bán "
            "(gồm thuế thu nhập cá nhân). Lợi suất tính theo giá đóng cửa so với giá tham chiếu "
            "từng ngày nên ngày giao dịch không hưởng quyền không tạo ra lỗ hay lãi giả.",
        ),
        (
            "Dữ liệu và mẫu",
            "{symbols} mã, {sessions} phiên. Có {signals} tín hiệu từ {start} đến {end}: "
            "{fills} khớp ({fill_rate}), {unfilled} không khớp vì mở cửa ở giá trần, {dropped} "
            "bị bỏ vì quá gần cuối dữ liệu (chưa có phiên vào lệnh hoặc chưa thoát được). "
            "{floor_rolls} lần thoát phải lùi vì nằm sàn.",
        ),
        (
            "Kết quả sau chi phí",
            "Lợi suất ròng trung bình mỗi lệnh {mean_net:+}, trung vị {median_net:+}, tỷ lệ lệnh "
            "có lãi {hit_rate}. Khoảng tin cậy {ci_level} (bootstrap theo khối ngày) của mức "
            "trung bình: {ci_low:+} đến {ci_high:+}. So với toàn bộ thị trường cùng ngày tín "
            "hiệu, chênh lệch trung bình là {mean_excess:+}.",
        ),
        (
            "So với vào lệnh ngẫu nhiên",
            "Với cùng số lệnh mỗi ngày nhưng chọn mã ngẫu nhiên ({n_random} lần mô phỏng), lợi "
            "suất ròng trung bình là {random_mean:+}. p-value hoán vị hai phía: {p_value}. "
            "t-stat gom theo ngày tín hiệu: {t_stat}.",
        ),
        (
            "Còn nguyên văn niềm tin?",
            "Nếu chỉ đo đóng cửa phiên sau so với đóng cửa phiên tín hiệu: trung bình {raw_mean:+}, "
            "chênh lệch so với thị trường cùng ngày {raw_excess:+}, {raw_hit} số tín hiệu tăng. "
            "Đây là số không giao dịch được: phải mua đúng giá đóng cửa phiên tín hiệu và T+2 "
            "không cho bán ở phiên sau. Chỉ dùng để đối chiếu với câu chữ của niềm tin.",
        ),
        (
            "Theo từng năm",
            "{years_pos} trên {years_total} năm có lợi suất ròng trung bình dương.\n\n"
            "| Năm | Số lệnh | Lợi suất ròng | Vượt thị trường | Tỷ lệ lãi |\n|---|---|---|---|---|\n"
            "{year_rows}",
        ),
        (
            "Danh mục tín hiệu",
            "Danh mục chia đều cho các lệnh đang mở, đã trừ chi phí: Sharpe {sharpe} so với "
            "{universe_sharpe} của toàn thị trường trong cùng các phiên. PSR {psr}; DSR {dsr} "
            "(số giả thuyết đã thử: {n_trials}).{q_sentence}",
        ),
        ("Kết luận thống kê", "{verdict_vi}."),
        (
            "Giới hạn",
            "Các lệnh chồng lấn theo thời gian nên số mẫu độc lập ít hơn số lệnh. Mô hình không "
            "có trượt giá, hàng chờ khớp hay tác động giá; lệnh mở cửa được coi là khớp ở giá "
            "mở cửa. Cổ tức tiền mặt không được cộng vào lợi suất. Kết quả quá khứ chỉ mô tả "
            "dữ liệu đã có và không nói trước tương lai.",
        ),
    ],
    "en": [
        ("The claim", "“{claim_en}”. This article measures statistics on past data only."),
        (
            "Test design",
            "The signal is decided at one session's close using data up to that close. The "
            "order enters at the next session's open; if that open equals the ceiling the buy "
            "order sits in the queue, counts as unfilled and is dropped from the sample. Shares "
            "settle T+2, so each trade is held at least {hold_min} sessions counting the entry "
            "day; here {hold} sessions with the exit at the close. If the exit day closes at "
            "the floor nobody can sell, so the exit rolls to the next session. Costs: {buy_cost} "
            "to buy and {sell_cost} to sell (personal income tax included). Returns chain each "
            "day's close against its reference price, so ex-rights days create no fake gain or "
            "loss.",
        ),
        (
            "Data and sample",
            "{symbols} stocks, {sessions} sessions. {signals} signals from {start} to {end}: "
            "{fills} filled ({fill_rate}), {unfilled} unfilled because the open was at the "
            "ceiling, {dropped} dropped because they sit too close to the end of the data (no "
            "next session or no exit yet). {floor_rolls} exits rolled because of a floor close.",
        ),
        (
            "Results after costs",
            "Mean net return per trade {mean_net:+}, median {median_net:+}, hit rate "
            "{hit_rate}. The {ci_level} confidence interval of the mean (block bootstrap over "
            "dates): {ci_low:+} to {ci_high:+}. Against all stocks on the same signal days the "
            "mean gap is {mean_excess:+}.",
        ),
        (
            "Versus random entries",
            "With the same number of trades per day but random stocks ({n_random} simulations) "
            "the mean net return is {random_mean:+}. Two-sided permutation p-value: {p_value}. "
            "Date-clustered t-statistic: {t_stat}.",
        ),
        (
            "The literal claim",
            "Measuring only the next close against the signal day's close: mean {raw_mean:+}, "
            "gap to the same-day market {raw_excess:+}, {raw_hit} of signals rose. This number "
            "is not tradable: it would need a buy exactly at the signal close and T+2 forbids "
            "selling the next session. It only checks the wording of the claim.",
        ),
        (
            "By year",
            "Mean net return was positive in {years_pos} of {years_total} years.\n\n"
            "| Year | Trades | Net return | Excess | Hit rate |\n|---|---|---|---|---|\n"
            "{year_rows}",
        ),
        (
            "Signal portfolio",
            "Equal-weight portfolio of open trades, net of costs: Sharpe {sharpe} against "
            "{universe_sharpe} for the whole market over the same sessions. PSR {psr}; DSR {dsr} "
            "(hypotheses tested: {n_trials}).{q_sentence}",
        ),
        ("Statistical verdict", "{verdict_en}."),
        (
            "Caveats",
            "Trades overlap in time, so independent samples are fewer than trades. The model has "
            "no slippage, queue position or market impact; orders at the open are assumed "
            "filled at the open price. Cash dividends are not added to returns. Past results "
            "describe existing data and do not predict the future.",
        ),
    ],
}
_Q_SENTENCE = {
    "vi": " Sau hiệu chỉnh nhiều giả thuyết (Benjamini-Hochberg), q-value là {q_value}.",
    "en": " After multiple-testing adjustment (Benjamini-Hochberg) the q-value is {q_value}.",
}


def myth_article(sheet: FactSheet, lang: str) -> str:
    """Markdown article via :func:`vietquant.studio.writer.article_markdown`."""
    if lang not in _SECTIONS:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    rows = "\n".join(
        render(
            f"| {{yr{n}_label}} | {{yr{n}_trades}} | {{yr{n}_mean:+}} | {{yr{n}_excess:+}} "
            f"| {{yr{n}_hit}} |",
            sheet,
            lang,
        )
        for n in range(1, int(sheet.value("years_total")) + 1)
    )
    q_sentence = render(_Q_SENTENCE[lang], sheet, lang) if "q_value" in sheet.facts else ""
    sections = [
        (
            heading,
            render(
                body.replace("{year_rows}", rows).replace("{q_sentence}", q_sentence), sheet, lang
            ),
        )
        for heading, body in _SECTIONS[lang]
    ]
    if sheet.provenance.get("source") == "synthetic":
        sections.insert(0, _SYNTHETIC_SECTION[lang])
    made = sheet.provenance.get("charts")
    charts = (
        []
        if made is not None and not made
        else [n for n in (made or [f"{b}.{lang}" for b in _CHARTS]) if n.endswith(f".{lang}")]
    )
    return article_markdown(sheet, lang, sections, charts=charts)
