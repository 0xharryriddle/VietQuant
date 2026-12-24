"""Exercise bank: multiple-choice research-method and market-rule concepts (private).

Options are shuffled by the seed; the key is the letter of the correct option.  Market facts in
the options are read from :mod:`vietquant.markets`.
"""

from __future__ import annotations

from vietquant.markets import get_market
from vietquant.training._bankkit import pct, t
from vietquant.training.records import Answer
from vietquant.training.tasks import Draft, register

_LETTERS = "ABCD"


def _choice(rng, name, question, right, wrong, why) -> Draft:
    """``question``/``right``/``wrong[i]``/``why`` are ``lang -> text`` callables."""
    order = [0, 1, 2, 3]
    rng.shuffle(order)
    key = _LETTERS[order.index(0)]
    options = [right, *wrong]

    def prompt(L):
        lines = [question(L), ""]
        lines += [f"{_LETTERS[i]}. {options[o](L)}" for i, o in enumerate(order)]
        lines.append(t(L, "Answer with one letter.", "Trả lời bằng một chữ cái."))
        return "\n".join(lines)

    return Draft(
        {"concept": name, "order": order},
        "curated concept item",
        Answer("choice", key, options=tuple(_LETTERS)),
        lambda L: [prompt(L)],
        lambda L: [why(L), t(L, f"The correct option is {key}.", f"Phương án đúng là {key}.")],
        lambda L: key,
    )


@register("concept_lookahead", "research_methods", 1, "Spot look-ahead bias")
def _lookahead(rng) -> Draft:
    return _choice(
        rng,
        "lookahead",
        lambda L: t(
            L,
            "Which backtest design has look-ahead bias?",
            "Thiết kế backtest nào mắc lỗi nhìn trước (look-ahead bias)?",
        ),
        lambda L: t(
            L,
            "The signal uses day t's close and the order fills at day t's close.",
            "Tín hiệu dùng giá đóng cửa ngày t và lệnh khớp ở giá đóng cửa ngày t.",
        ),
        [
            lambda L: t(
                L,
                "The signal uses day t's close and the order fills at day t+1's open.",
                "Tín hiệu dùng giá đóng cửa ngày t và lệnh khớp ở giá mở cửa ngày t+1.",
            ),
            lambda L: t(
                L,
                "Fundamentals are used only after their announcement date.",
                "Dữ liệu cơ bản chỉ được dùng sau ngày công bố.",
            ),
            lambda L: t(
                L,
                "Index members are taken as of each rebalance date.",
                "Thành phần chỉ số được lấy theo từng ngày tái cơ cấu.",
            ),
        ],
        lambda L: t(
            L,
            "A close is only known after the session ends, so filling at that same "
            "close uses information the trader could not act on.",
            "Giá đóng cửa chỉ biết sau khi phiên kết thúc, nên khớp lệnh ở chính giá đó "
            "là dùng thông tin mà nhà giao dịch chưa thể hành động.",
        ),
    )


@register("concept_survivorship", "research_methods", 1, "Spot survivorship bias")
def _survivor(rng) -> Draft:
    return _choice(
        rng,
        "survivorship",
        lambda L: t(
            L,
            "A study tests a stock-picking rule on today's VN30 members over the "
            "past ten years. What is the main problem?",
            "Một nghiên cứu kiểm định quy tắc chọn cổ phiếu trên các mã VN30 hiện tại "
            "trong mười năm qua. Vấn đề chính là gì?",
        ),
        lambda L: t(
            L,
            "Survivorship bias: stocks that dropped out or delisted are missing.",
            "Thiên lệch sống sót: các mã đã rời rổ hoặc hủy niêm yết bị bỏ sót.",
        ),
        [
            lambda L: t(
                L,
                "Too few observations to estimate volatility.",
                "Quá ít quan sát để ước lượng độ biến động.",
            ),
            lambda L: t(
                L,
                "Transaction costs are always negligible for VN30 stocks.",
                "Chi phí giao dịch của cổ phiếu VN30 luôn không đáng kể.",
            ),
            lambda L: t(
                L,
                "Ten years is too long for any backtest.",
                "Mười năm là quá dài cho mọi backtest.",
            ),
        ],
        lambda L: t(
            L,
            "Today's members are the survivors; a point-in-time universe uses the "
            "members listed on each date.",
            "Thành phần hiện tại là những mã sống sót; vũ trụ theo thời điểm dùng các mã "
            "có trong rổ tại từng ngày.",
        ),
    )


@register("concept_multiple_testing", "research_methods", 2, "Why the best of many runs misleads")
def _multiple(rng) -> Draft:
    return _choice(
        rng,
        "multiple_testing",
        lambda L: t(
            L,
            "You ran 200 parameter combinations and report the best Sharpe. What "
            "should accompany that number?",
            "Bạn chạy 200 tổ hợp tham số và báo cáo Sharpe tốt nhất. Con số đó cần đi kèm điều gì?",
        ),
        lambda L: t(
            L,
            "The trial count and a deflated Sharpe or PBO estimate.",
            "Số lần thử và Sharpe giảm phát hoặc ước lượng PBO.",
        ),
        [
            lambda L: t(
                L,
                "Nothing; the best run is the strategy's expected Sharpe.",
                "Không gì cả; lần chạy tốt nhất là Sharpe kỳ vọng của chiến lược.",
            ),
            lambda L: t(
                L,
                "The median Sharpe of the 200 runs instead of the best.",
                "Chỉ cần Sharpe trung vị của 200 lần chạy thay cho tốt nhất.",
            ),
            lambda L: t(
                L,
                "A longer chart of the best equity curve.",
                "Một biểu đồ dài hơn của đường vốn tốt nhất.",
            ),
        ],
        lambda L: t(
            L,
            "The maximum of many noisy estimates is biased upward; deflating by the "
            "number of trials corrects for selection.",
            "Giá trị lớn nhất của nhiều ước lượng nhiễu bị lệch lên; giảm phát theo số "
            "lần thử hiệu chỉnh cho việc chọn lọc.",
        ),
    )


@register("concept_vn_selling", "vn_market", 1, "When bought shares can be sold on HOSE")
def _selling(rng) -> Draft:
    rules = get_market("vn.hose")
    n = rules.settlement_days
    assert rules.band is not None  # HOSE has a daily band
    band = rules.band.pct
    return _choice(
        rng,
        "vn_selling",
        lambda L: t(
            L,
            "On HOSE, shares bought on trading day T can first be sold on which day?",
            "Trên HOSE, cổ phiếu được mua trong phiên T có thể bán sớm nhất vào ngày nào?",
        ),
        lambda L: f"T+{n}",
        [
            lambda L: "T+0",
            lambda L: f"T+{n + 1}",
            lambda L: t(
                L,
                f"Any day, once the price moves {pct(float(band), L, 0)}.",
                f"Bất kỳ ngày nào, khi giá biến động {pct(float(band), L, 0)}.",
            ),
        ],
        lambda L: t(
            L,
            f"HOSE settles T+{n} and shares cannot be sold before they settle.",
            f"HOSE thanh toán T+{n} và cổ phiếu chưa về tài khoản thì chưa được bán.",
        ),
    )
