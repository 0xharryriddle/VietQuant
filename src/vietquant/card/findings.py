"""Vietnamese text for the diagnostics stored on a Research Card.

A card stores each finding (``research/diagnostics.py``) in English whatever the card's
language, so the rendered Vietnamese page translates it at render time.  The patterns port the
Vietnamese table of ``viz/assets/dashboard.js`` (``VI``) and cover every title and fix the
diagnostics produce.  A text with no pattern is shown as stored; the plural suffixes ``(s)`` of
older cards are matched as well as real plurals.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

__all__ = ["severity_word", "translate_finding"]

_SEVERITY = {
    "en": {
        "info": "Info",
        "low": "Low",
        "warn": "Warning",
        "medium": "Medium",
        "high": "High",
    },
    "vi": {
        "info": "Thông tin",
        "low": "Thấp",
        "warn": "Cảnh báo",
        "medium": "Trung bình",
        "high": "Cao",
    },
}

_N = r"(\d+)"
_ANY = r"(.+?)"
_PL = r"(?:\(s\)|s)?"  # order, orders and the older order(s)

# (pattern, Vietnamese); {0}, {1} are the captured groups
_PATTERNS: tuple[tuple[str, str], ...] = (
    # ---- titles
    (
        rf"^Only {_N} round trips?: the Sharpe ratio is unreliable$",
        "Chỉ có {0} vòng giao dịch: tỷ lệ Sharpe không đáng tin",
    ),
    (
        rf"^The top 3 trades make {_ANY} of the total profit$",
        "3 giao dịch lớn nhất tạo ra {0} tổng lợi nhuận",
    ),
    (
        rf"^{_ANY} of block-bootstrapped curves have a Sharpe of 0 or less$",
        "{0} đường vốn bootstrap theo khối có Sharpe bằng 0 hoặc thấp hơn",
    ),
    (
        rf"^{_N} orders?{_PL} (?:was|were) rejected outside the daily price band$",
        "{0} lệnh bị từ chối vì nằm ngoài biên độ giá ngày",
    ),
    (
        rf"^{_N} sells?{_PL} (?:was|were) blocked because the shares were not settled$",
        "{0} lệnh bán bị chặn vì cổ phiếu chưa hoàn tất thanh toán",
    ),
    (
        rf"^{_N} orders?{_PL} (?:was|were) rejected on lot or odd-lot rules$",
        "{0} lệnh bị từ chối do quy tắc lô chẵn và lô lẻ",
    ),
    (
        rf"^{_N} orders?{_PL} (?:was|were) rejected by the leverage limit$",
        "{0} lệnh bị từ chối bởi giới hạn đòn bẩy",
    ),
    (
        rf"^{_N} margin calls?{_PL} hit the account$",
        "{0} lần gọi ký quỹ đối với tài khoản",
    ),
    (r"^No transaction fees were charged$", "Không ghi nhận phí giao dịch"),
    (
        r"^Stress commission, taxes and slippage\. The fee sensitivity holds fills fixed; "
        r"it is not a forecast and does not rule out price impact already in the fills\.$",
        "Hãy thử tăng phí, thuế và trượt giá. Phép tính giữ nguyên các lần khớp, không dự báo "
        "kết quả và không loại trừ tác động giá đã có trong giá khớp.",
    ),
    (
        rf"^Fees and tax eat {_ANY} of the gross profit$",
        "Phí và thuế ăn mất {0} lợi nhuận gộp",
    ),
    (
        rf"^The account is invested only {_ANY} of the time on average$",
        "Tài khoản chỉ được đầu tư trung bình {0} thời gian",
    ),
    (
        r"^The benchmark returned more with less volatility$",
        "Chỉ số chuẩn cho lợi suất cao hơn với biến động thấp hơn",
    ),
    (
        rf"^{_N} fills?{_PL} (?:happened|were made) inside the first {_N} bars, "
        r"before the indicators warm up$",
        "{0} lệnh khớp xảy ra trong {1} nến đầu, trước khi các chỉ báo khởi động xong",
    ),
    (
        rf"^The run covers {_N} named stress windows?{_PL}$",
        "Lần chạy bao gồm {0} giai đoạn căng thẳng có tên",
    ),
    (
        rf"^The strategy has {_N} parameters: a high risk of overfitting$",
        "Chiến lược có {0} tham số: nguy cơ quá khớp cao",
    ),
    # ---- fixes
    (
        rf"^Test on more history or more symbols until there are at least {_N} round trips, "
        r"and read the probabilistic Sharpe, not the point estimate\.$",
        "Hãy kiểm tra trên nhiều lịch sử hoặc nhiều mã hơn cho đến khi có ít nhất {0} vòng giao "
        "dịch, và đọc Sharpe xác suất thay vì ước lượng điểm.",
    ),
    (
        rf"^Test on more history or more symbols until there are at least {_N} round trips, "
        rf"and read the probabilistic Sharpe, not the point estimate\. "
        rf"At this Sharpe the minimum track record is about {_N} observations\.$",
        "Hãy kiểm tra trên nhiều lịch sử hoặc nhiều mã hơn cho đến khi có ít nhất {0} vòng giao "
        "dịch, và đọc Sharpe xác suất thay vì ước lượng điểm. Với mức Sharpe này, độ dài hồ sơ "
        "tối thiểu là khoảng {1} quan sát.",
    ),
    (
        r"^The edge rests on a few outliers\. Re-run without the best trades; if the result "
        r"disappears, widen the sample or find what makes those trades special\.$",
        "Lợi thế dựa vào vài giao dịch ngoại lệ. Hãy chạy lại khi bỏ các giao dịch tốt nhất; "
        "nếu kết quả biến mất, hãy mở rộng mẫu hoặc tìm xem điều gì làm những giao dịch đó đặc "
        "biệt.",
    ),
    (
        r"^The positive Sharpe could be luck of the path\. Lengthen the sample, test out of "
        r"sample, and count every trial you ran \(deflated Sharpe\)\.$",
        "Sharpe dương có thể chỉ là may mắn của đường đi. Hãy kéo dài mẫu, kiểm tra ngoài mẫu và "
        "đếm mọi lần thử đã chạy (Sharpe giảm phát).",
    ),
    (
        r"^Price orders inside the floor/ceiling of the day, or use market-to-limit; a "
        r"ceiling-locked stock cannot be bought and a floor-locked one cannot be sold\.$",
        "Hãy đặt giá lệnh trong khoảng sàn và trần của ngày, hoặc dùng lệnh thị trường chuyển "
        "giá giới hạn (market-to-limit); cổ phiếu khóa trần không mua được và cổ phiếu khóa sàn "
        "không bán được.",
    ),
    (
        r"^Hold positions at least the settlement period \(T\+n\) before the exit, or size "
        r"sells to the settled quantity; the strategy assumes it can turn over faster\.$",
        "Hãy giữ vị thế ít nhất bằng chu kỳ thanh toán (T+n) trước khi thoát, hoặc đặt khối "
        "lượng bán theo số lượng đã về tài khoản; chiến lược đang giả định xoay vòng nhanh hơn "
        "thực tế.",
    ),
    (
        r"^Round order quantities down to a multiple of the lot size \(100 on HOSE/HNX\) "
        r"before submitting\.$",
        "Hãy làm tròn xuống khối lượng lệnh về bội số của lô (100 trên HOSE/HNX) trước khi gửi.",
    ),
    (
        r"^Size positions to the account's max_leverage, or raise it only if the broker really "
        r"lends that much\.$",
        "Hãy định cỡ vị thế theo max_leverage của tài khoản, hoặc chỉ nâng giới hạn này nếu "
        "nhà môi giới thật sự cho vay chừng đó.",
    ),
    (
        r"^Cut leverage or add a position-level stop; a live account would have been "
        r"force-liquidated at these points\.$",
        "Hãy giảm đòn bẩy hoặc thêm lệnh dừng lỗ theo từng vị thế; tài khoản thật đã bị bán giải "
        "chấp ở những thời điểm này.",
    ),
    (
        r"^Trade less: widen the signal threshold, lengthen the holding period or rebalance "
        r"less often, and re-test with the market's real fees and sell tax\.$",
        "Hãy giao dịch ít hơn: nới ngưỡng tín hiệu, kéo dài thời gian nắm giữ hoặc tái cân bằng "
        "thưa hơn, rồi kiểm tra lại với phí và thuế bán thực tế của thị trường.",
    ),
    (
        r"^Cash earns nothing here: raise position size, add symbols, or compare the result "
        r"with the same risk on a smaller capital base\.$",
        "Tiền mặt không sinh lời ở đây: hãy tăng cỡ vị thế, thêm mã, hoặc so sánh kết quả với "
        "cùng mức rủi ro trên vốn nhỏ hơn.",
    ),
    (
        r"^A buy-and-hold of the benchmark dominates this strategy; justify the extra risk or "
        r"drop the idea\.$",
        "Mua và nắm giữ chỉ số chuẩn vượt trội chiến lược này; hãy biện minh cho rủi ro tăng "
        "thêm hoặc bỏ ý tưởng.",
    ),
    (
        rf"^Do not trade before {_N} bars of history exist, or start the backtest {_N} bars "
        r"earlier and drop that stretch from the metrics\.$",
        "Đừng giao dịch trước khi có {0} nến lịch sử, hoặc bắt đầu backtest sớm hơn {1} nến và "
        "loại đoạn đó khỏi các số đo.",
    ),
    (
        r"^Compare these returns with the full-period numbers; a strategy that only works "
        r"outside stress has hidden tail risk\.$",
        "Hãy so sánh các lợi suất này với số liệu cả giai đoạn; chiến lược chỉ hiệu quả ngoài "
        "giai đoạn căng thẳng thì có rủi ro đuôi bị che giấu.",
    ),
    (
        rf"^Cut it to at most {_N} parameters, fix the weak ones by theory, and count the "
        r"search when you tuned them\.$",
        "Hãy giảm xuống tối đa {0} tham số, cố định các tham số yếu theo lý thuyết, và tính cả "
        "lần tìm kiếm nếu bạn đã tinh chỉnh chúng.",
    ),
)
_COMPILED = tuple((re.compile(p), vi) for p, vi in _PATTERNS)


def severity_word(severity: str, lang: str) -> str:
    """The severity of a finding as a word (an unknown severity is shown as stored)."""
    return _SEVERITY[lang].get(severity, severity)


def _vi(text: str) -> str:
    for pattern, vi in _COMPILED:
        hit = pattern.match(text)
        if hit:
            return vi.format(*hit.groups())
    return text


def translate_finding(item: Mapping[str, Any], lang: str) -> tuple[str, str, str]:
    """``(severity word, title, fix)`` of one stored finding, in ``lang``."""
    title = str(item.get("title") or item.get("id", ""))
    fix = str(item.get("fix", ""))
    if lang == "vi":
        title, fix = _vi(title), _vi(fix)
    return severity_word(str(item.get("severity", "")), lang), title, fix
