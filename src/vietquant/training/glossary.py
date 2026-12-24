"""Curated bilingual (Vietnamese / English) glossary of quant, finance and Vietnam-market terms.

Every entry is written by hand for VietQuant: a key, the English and Vietnamese term, a one to
three sentence definition in each language, an optional plain-Unicode formula, the keys of
related entries and a category.  The glossary feeds the pre-training corpus
(:func:`glossary_documents`) and can be used as a reference by other builders.

Honest limits: the definitions are concise textbook-level explanations, not legal or regulatory
text.  The ``vn-market`` entries repeat the venue rules of the *registry*
(:mod:`vietquant.markets`, as of the date stated in that module); the exchanges change those
rules, and ``vietquant.markets`` is the source of truth, not this file (a test cross-checks the
numbers).  Foreign-ownership limits differ per company and sector and are deliberately not listed.
Nothing here is investment advice.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from vietquant.training.records import Document, TrainingDataError, content_id, require_langs

__all__ = ["CATEGORIES", "TERMS", "Term", "glossary_documents", "term"]

CATEGORIES = (
    "returns",
    "performance",
    "risk",
    "microstructure",
    "derivatives",
    "portfolio",
    "statistics",
    "research-methods",
    "vn-market",
    "fund",
    "macro",
)


@dataclass(frozen=True)
class Term:
    """One glossary entry; ``formula`` is plain Unicode and empty when there is none."""

    key: str
    category: str
    en: str
    vi: str
    en_def: str
    vi_def: str
    formula: str = ""
    related: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise TrainingDataError(
                f"glossary term {self.key!r}: unknown category {self.category!r}"
            )
        for text in (self.vi, self.vi_def):
            if unicodedata.normalize("NFC", text) != text:
                raise TrainingDataError(f"glossary term {self.key!r}: Vietnamese text not NFC")


def _t(
    key: str,
    category: str,
    en: str,
    vi: str,
    en_def: str,
    vi_def: str,
    formula: str = "",
    related: str = "",
) -> Term:
    return Term(key, category, en, vi, en_def, vi_def, formula, tuple(related.split()))


_RETURNS = (
    _t(
        "simple_return",
        "returns",
        "Simple return",
        "Lợi suất đơn giản",
        "The percentage change in price over one period, including any income paid in it.",
        "Phần trăm thay đổi của giá trong một kỳ, có tính cả thu nhập nhận được trong kỳ đó.",
        "r = (P₁ + D₁ − P₀) / P₀",
        "log_return total_return cumulative_return",
    ),
    _t(
        "log_return",
        "returns",
        "Log return",
        "Lợi suất logarit",
        "The natural logarithm of the price ratio. Log returns add across periods, which makes "
        "them convenient for statistical models.",
        "Logarit tự nhiên của tỷ số giá. Lợi suất logarit cộng dồn được qua các kỳ nên thuận "
        "tiện cho các mô hình thống kê.",
        "r = ln(P₁ / P₀)",
        "simple_return cumulative_return",
    ),
    _t(
        "total_return",
        "returns",
        "Total return",
        "Tổng lợi suất",
        "Return that includes price change plus dividends and other distributions, "
        "assumed reinvested.",
        "Lợi suất gồm cả thay đổi giá lẫn cổ tức và các khoản phân phối khác, giả định được "
        "tái đầu tư.",
        "",
        "simple_return dividend",
    ),
    _t(
        "cumulative_return",
        "returns",
        "Cumulative return",
        "Lợi suất tích lũy",
        "The compounded return over several periods, obtained by multiplying the growth "
        "factors of each period.",
        "Lợi suất gộp qua nhiều kỳ, tính bằng cách nhân các hệ số tăng trưởng của từng kỳ.",
        "R = ∏(1 + rₜ) − 1",
        "simple_return cagr",
    ),
    _t(
        "cagr",
        "returns",
        "Compound annual growth rate (CAGR)",
        "Tốc độ tăng trưởng kép hằng năm (CAGR)",
        "The constant yearly rate that would turn the starting value into the ending value "
        "over the same span.",
        "Tốc độ tăng đều hằng năm sẽ đưa giá trị ban đầu thành giá trị cuối kỳ trong cùng "
        "khoảng thời gian.",
        "CAGR = (V_end / V_start)^(1/năm) − 1",
        "cumulative_return annualized_volatility",
    ),
    _t(
        "excess_return",
        "returns",
        "Excess return",
        "Lợi suất vượt trội",
        "The return of an asset minus the return of a reference, usually the risk-free rate "
        "or a benchmark.",
        "Lợi suất của một tài sản trừ đi lợi suất của mốc so sánh, thường là lãi suất phi rủi ro "
        "hoặc chỉ số tham chiếu.",
        "eₜ = rₜ − r_f,ₜ",
        "alpha sharpe_ratio risk_free_rate",
    ),
    _t(
        "alpha",
        "returns",
        "Alpha",
        "Alpha",
        "The part of a return not explained by exposure to the chosen risk factors, "
        "estimated as the intercept of a factor regression.",
        "Phần lợi suất không giải thích được bằng mức phơi nhiễm với các nhân tố rủi ro đã chọn, "
        "ước lượng bằng hệ số chặn của hồi quy nhân tố.",
        "rᵢ − r_f = α + β(r_m − r_f) + ε",
        "beta excess_return factor_exposure",
    ),
    _t(
        "beta",
        "returns",
        "Beta",
        "Beta",
        "The sensitivity of an asset's returns to the returns of the market or another "
        "factor: the regression slope.",
        "Độ nhạy của lợi suất một tài sản với lợi suất của thị trường hoặc một nhân tố khác, "
        "chính là hệ số góc của hồi quy.",
        "β = Cov(rᵢ, r_m) / Var(r_m)",
        "alpha correlation covariance",
    ),
    _t(
        "active_return",
        "returns",
        "Active return",
        "Lợi suất chủ động",
        "The difference between a portfolio's return and its benchmark's return over the "
        "same period.",
        "Chênh lệch giữa lợi suất của danh mục và lợi suất của chỉ số tham chiếu trong cùng kỳ.",
        "a = r_p − r_b",
        "tracking_error information_ratio",
    ),
    _t(
        "dividend",
        "returns",
        "Dividend",
        "Cổ tức",
        "A distribution of company profit to shareholders, paid in cash or in extra shares. "
        "The price usually adjusts down on the ex-dividend date.",
        "Phần lợi nhuận công ty chia cho cổ đông, trả bằng tiền mặt hoặc bằng cổ phiếu. "
        "Giá thường được điều chỉnh giảm vào ngày giao dịch không hưởng quyền.",
        "",
        "total_return ex_rights_date",
    ),
    _t(
        "risk_free_rate",
        "returns",
        "Risk-free rate",
        "Lãi suất phi rủi ro",
        "The return of an asset taken to have no default risk, such as a short government "
        "bill; it is the base for excess returns.",
        "Lợi suất của một tài sản được xem là không có rủi ro vỡ nợ, chẳng hạn tín phiếu "
        "chính phủ ngắn hạn; đây là mốc để tính lợi suất vượt trội.",
        "",
        "excess_return sharpe_ratio",
    ),
)

_PERFORMANCE = (
    _t(
        "sharpe_ratio",
        "performance",
        "Sharpe ratio",
        "Tỷ số Sharpe",
        "The mean excess return per unit of return volatility. Annualise it by multiplying "
        "a daily ratio by √252 when returns are close to independent.",
        "Lợi suất vượt trội trung bình trên mỗi đơn vị biến động của lợi suất. Quy ra năm bằng "
        "cách nhân tỷ số theo ngày với √252 khi các lợi suất gần như độc lập.",
        "SR = (μ − r_f) / σ",
        "volatility excess_return deflated_sharpe sortino_ratio",
    ),
    _t(
        "sortino_ratio",
        "performance",
        "Sortino ratio",
        "Tỷ số Sortino",
        "Like the Sharpe ratio but divides by downside deviation, so only returns below the "
        "target count as risk.",
        "Giống tỷ số Sharpe nhưng chia cho độ lệch giảm, nên chỉ những lợi suất thấp hơn "
        "ngưỡng mục tiêu mới được tính là rủi ro.",
        "Sortino = (μ − MAR) / σ_down",
        "sharpe_ratio downside_deviation",
    ),
    _t(
        "information_ratio",
        "performance",
        "Information ratio",
        "Tỷ số thông tin",
        "Mean active return divided by its standard deviation (tracking error); it measures "
        "consistency against a benchmark.",
        "Lợi suất chủ động trung bình chia cho độ lệch chuẩn của nó (sai số bám sát); "
        "đo mức nhất quán so với chỉ số tham chiếu.",
        "IR = mean(a) / std(a)",
        "active_return tracking_error sharpe_ratio",
    ),
    _t(
        "calmar_ratio",
        "performance",
        "Calmar ratio",
        "Tỷ số Calmar",
        "Annualised return divided by the absolute maximum drawdown over the same window.",
        "Lợi suất hằng năm chia cho giá trị tuyệt đối của mức sụt giảm tối đa trong cùng "
        "khoảng thời gian.",
        "Calmar = CAGR / |MDD|",
        "max_drawdown cagr",
    ),
    _t(
        "deflated_sharpe",
        "performance",
        "Deflated Sharpe ratio",
        "Tỷ số Sharpe hiệu chỉnh",
        "A Sharpe ratio adjusted for how many strategies were tried and for skewness and "
        "kurtosis, giving the probability the true Sharpe ratio is above zero.",
        "Tỷ số Sharpe được hiệu chỉnh theo số chiến lược đã thử cùng độ lệch và độ nhọn, "
        "cho ra xác suất để Sharpe thực sự lớn hơn không.",
        "",
        "sharpe_ratio data_snooping multiple_testing",
    ),
    _t(
        "hit_rate",
        "performance",
        "Hit rate",
        "Tỷ lệ thắng",
        "The share of periods or trades with a positive result. It means little without the "
        "size of average wins and losses.",
        "Tỷ lệ số kỳ hoặc số lệnh có kết quả dương. Con số này ít ý nghĩa nếu thiếu quy mô "
        "của khoản lãi và khoản lỗ trung bình.",
        "hit = #(r > 0) / n",
        "profit_factor",
    ),
    _t(
        "profit_factor",
        "performance",
        "Profit factor",
        "Hệ số lợi nhuận",
        "Gross profits divided by gross losses over a set of trades; above 1 means profits "
        "exceeded losses.",
        "Tổng lãi chia cho tổng lỗ của một tập giao dịch; lớn hơn 1 nghĩa là lãi lớn hơn lỗ.",
        "PF = Σ lãi / |Σ lỗ|",
        "hit_rate",
    ),
)

_RISK = (
    _t(
        "variance",
        "risk",
        "Variance",
        "Phương sai",
        "The mean squared deviation of a variable from its mean; the square of volatility.",
        "Trung bình bình phương độ lệch của một biến so với trung bình của nó; bằng bình "
        "phương của độ biến động.",
        "σ² = E[(r − μ)²]",
        "volatility covariance",
    ),
    _t(
        "volatility",
        "risk",
        "Volatility",
        "Độ biến động",
        "The standard deviation of returns, the usual measure of how widely returns vary.",
        "Độ lệch chuẩn của lợi suất, thước đo thông dụng cho mức dao động rộng hay hẹp "
        "của lợi suất.",
        "σ = √Var(r)",
        "annualized_volatility variance implied_volatility",
    ),
    _t(
        "annualized_volatility",
        "risk",
        "Annualised volatility",
        "Độ biến động quy năm",
        "Periodic volatility scaled to one year, by √252 for daily returns, assuming "
        "uncorrelated returns.",
        "Độ biến động theo kỳ được quy về một năm, nhân với √252 đối với lợi suất ngày, "
        "với giả định các lợi suất không tương quan.",
        "σ_năm = σ_ngày × √252",
        "volatility",
    ),
    _t(
        "covariance",
        "risk",
        "Covariance",
        "Hiệp phương sai",
        "A measure of how two return series move together; positive when they tend to "
        "deviate from their means in the same direction.",
        "Thước đo mức hai chuỗi lợi suất cùng biến động; dương khi chúng có xu hướng lệch "
        "khỏi trung bình theo cùng một hướng.",
        "Cov(x, y) = E[(x − μₓ)(y − μᵧ)]",
        "correlation variance covariance_shrinkage",
    ),
    _t(
        "correlation",
        "risk",
        "Correlation",
        "Tương quan",
        "Covariance scaled by both standard deviations, so it lies between −1 and 1.",
        "Hiệp phương sai chia cho tích hai độ lệch chuẩn, nên nằm trong khoảng từ −1 đến 1.",
        "ρ = Cov(x, y) / (σₓσᵧ)",
        "covariance diversification",
    ),
    _t(
        "drawdown",
        "risk",
        "Drawdown",
        "Mức sụt giảm",
        "The fall of the portfolio value from its previous peak, as a fraction of that peak.",
        "Mức giảm của giá trị danh mục so với đỉnh trước đó, tính theo tỷ lệ của đỉnh đó.",
        "DDₜ = Vₜ / max(Vₛ, s ≤ t) − 1",
        "max_drawdown calmar_ratio",
    ),
    _t(
        "max_drawdown",
        "risk",
        "Maximum drawdown",
        "Mức sụt giảm tối đa",
        "The largest drawdown observed in the sample. It depends on the path and the window "
        "length, so it is only a lower bound for future losses.",
        "Mức sụt giảm lớn nhất quan sát được trong mẫu. Nó phụ thuộc vào đường đi và độ dài "
        "mẫu, nên chỉ là cận dưới cho các khoản lỗ trong tương lai.",
        "MDD = min DDₜ",
        "drawdown calmar_ratio",
    ),
    _t(
        "var",
        "risk",
        "Value at Risk (VaR)",
        "Giá trị chịu rủi ro (VaR)",
        "The loss that is exceeded with probability 1 − α over a horizon, for example the "
        "5% quantile of the return distribution. It says nothing about how large losses "
        "beyond it are.",
        "Mức lỗ bị vượt qua với xác suất 1 − α trong một kỳ hạn, chẳng hạn phân vị 5% của "
        "phân phối lợi suất. Chỉ số này không cho biết các khoản lỗ vượt ngưỡng lớn đến đâu.",
        "VaR_α = −Q_α(r)",
        "expected_shortfall backtest_var",
    ),
    _t(
        "expected_shortfall",
        "risk",
        "Expected shortfall (CVaR)",
        "Tổn thất kỳ vọng (ES, CVaR)",
        "The average loss in the worst (1 − α) share of outcomes, that is beyond the VaR. "
        "It is a coherent risk measure.",
        "Mức lỗ trung bình trong phần (1 − α) kết quả xấu nhất, tức là vượt quá VaR. "
        "Đây là một thước đo rủi ro nhất quán (coherent).",
        "ES_α = −E[r | r ≤ Q_α(r)]",
        "var tail_risk",
    ),
    _t(
        "backtest_var",
        "risk",
        "VaR backtest",
        "Kiểm định ngược VaR",
        "A test that compares the number of days losses exceeded VaR with the number expected "
        "at the stated level, for example with the Kupiec proportion-of-failures test.",
        "Phép kiểm tra so sánh số ngày lỗ vượt VaR với số ngày kỳ vọng ở mức tin cậy đã nêu, "
        "chẳng hạn bằng kiểm định tỷ lệ vi phạm của Kupiec.",
        "",
        "var expected_shortfall",
    ),
    _t(
        "downside_deviation",
        "risk",
        "Downside deviation",
        "Độ lệch giảm",
        "The root mean square of returns below a minimum acceptable return; returns above it "
        "count as zero.",
        "Căn bậc hai của trung bình bình phương các lợi suất thấp hơn ngưỡng tối thiểu chấp "
        "nhận được; lợi suất cao hơn ngưỡng tính bằng không.",
        "σ_down = √E[min(r − MAR, 0)²]",
        "sortino_ratio volatility",
    ),
    _t(
        "tracking_error",
        "risk",
        "Tracking error",
        "Sai số bám sát",
        "The standard deviation of active returns against a benchmark.",
        "Độ lệch chuẩn của lợi suất chủ động so với chỉ số tham chiếu.",
        "TE = std(r_p − r_b)",
        "active_return information_ratio",
    ),
    _t(
        "ewma_volatility",
        "risk",
        "EWMA volatility",
        "Độ biến động EWMA",
        "A volatility estimate that weights recent squared returns more, using an exponential "
        "decay factor λ.",
        "Ước lượng độ biến động đặt trọng số lớn hơn cho các bình phương lợi suất gần đây, "
        "dùng hệ số suy giảm mũ λ.",
        "σ²ₜ = λσ²ₜ₋₁ + (1 − λ)rₜ₋₁²",
        "garch volatility",
    ),
    _t(
        "garch",
        "risk",
        "GARCH",
        "GARCH",
        "A model in which today's conditional variance depends on yesterday's squared shock "
        "and variance, capturing volatility clustering.",
        "Mô hình trong đó phương sai có điều kiện hôm nay phụ thuộc vào cú sốc bình phương và "
        "phương sai hôm qua, nhờ đó mô tả được hiện tượng biến động tụ cụm.",
        "σ²ₜ = ω + αεₜ₋₁² + βσ²ₜ₋₁",
        "ewma_volatility volatility heteroskedasticity",
    ),
    _t(
        "realized_volatility",
        "risk",
        "Realised volatility",
        "Độ biến động thực hiện",
        "Volatility computed from the sum of squared intraday returns over a period, "
        "which is why high-frequency data matter.",
        "Độ biến động tính từ tổng bình phương các lợi suất trong ngày của một kỳ, "
        "vì vậy dữ liệu tần suất cao rất quan trọng.",
        "RV = Σ rᵢ²",
        "volatility garch",
    ),
    _t(
        "skewness",
        "risk",
        "Skewness",
        "Độ lệch (skewness)",
        "The third standardised moment of returns; negative skew means a longer left tail "
        "of large losses.",
        "Moment chuẩn hóa bậc ba của lợi suất; độ lệch âm nghĩa là đuôi bên trái, nơi có các "
        "khoản lỗ lớn, dài hơn.",
        "S = E[(r − μ)³] / σ³",
        "kurtosis tail_risk",
    ),
    _t(
        "kurtosis",
        "risk",
        "Kurtosis",
        "Độ nhọn (kurtosis)",
        "The fourth standardised moment; a value above 3 means fatter tails than the normal "
        "distribution.",
        "Moment chuẩn hóa bậc bốn; giá trị lớn hơn 3 nghĩa là đuôi dày hơn phân phối chuẩn.",
        "K = E[(r − μ)⁴] / σ⁴",
        "skewness tail_risk",
    ),
    _t(
        "tail_risk",
        "risk",
        "Tail risk",
        "Rủi ro đuôi",
        "The risk of extreme outcomes far from the mean, which normal models understate when "
        "returns have fat tails.",
        "Rủi ro của các kết quả cực đoan nằm xa giá trị trung bình, mà mô hình chuẩn thường "
        "đánh giá thấp khi lợi suất có đuôi dày.",
        "",
        "extreme_value_theory expected_shortfall kurtosis",
    ),
    _t(
        "stress_test",
        "risk",
        "Stress test",
        "Kiểm tra sức chịu đựng (stress test)",
        "An estimate of portfolio loss under a hypothetical or historical shock, such as a "
        "market fall combined with a jump in correlations.",
        "Ước tính khoản lỗ của danh mục khi xảy ra một cú sốc giả định hoặc có thật trong "
        "quá khứ, chẳng hạn thị trường giảm mạnh cùng lúc các tương quan tăng vọt.",
        "",
        "var tail_risk",
    ),
    _t(
        "leverage",
        "risk",
        "Leverage",
        "Đòn bẩy",
        "The ratio of exposure to capital. It scales both gains and losses, and can wipe out "
        "capital when losses exceed the margin posted.",
        "Tỷ số giữa mức phơi nhiễm và vốn. Đòn bẩy khuếch đại cả lãi lẫn lỗ, và có thể làm "
        "mất hết vốn khi khoản lỗ vượt quá ký quỹ.",
        "L = giá trị vị thế / vốn",
        "margin_requirement gross_exposure",
    ),
    _t(
        "liquidity_risk",
        "risk",
        "Liquidity risk",
        "Rủi ro thanh khoản",
        "The risk that a position cannot be traded at a fair price in the needed time without "
        "moving the price against you.",
        "Rủi ro không thể giao dịch một vị thế ở mức giá hợp lý trong thời gian cần thiết mà "
        "không làm giá di chuyển bất lợi.",
        "",
        "market_impact bid_ask_spread",
    ),
)

_MICROSTRUCTURE = (
    _t(
        "bid_ask_spread",
        "microstructure",
        "Bid-ask spread",
        "Chênh lệch mua-bán",
        "The gap between the best ask and the best bid; a basic cost of trading immediately.",
        "Khoảng chênh giữa giá chào bán tốt nhất và giá đặt mua tốt nhất; là một chi phí cơ "
        "bản khi giao dịch ngay.",
        "s = P_ask − P_bid",
        "mid_price limit_order_book slippage",
    ),
    _t(
        "mid_price",
        "microstructure",
        "Mid price",
        "Giá trung điểm",
        "The average of the best bid and best ask.",
        "Trung bình của giá đặt mua tốt nhất và giá chào bán tốt nhất.",
        "m = (P_bid + P_ask) / 2",
        "bid_ask_spread micro_price",
    ),
    _t(
        "micro_price",
        "microstructure",
        "Micro-price",
        "Giá vi mô (micro-price)",
        "A mid-price weighted by the quantities at the best quotes, leaning toward the side "
        "with less depth; a short-horizon price estimate.",
        "Giá trung điểm có trọng số theo khối lượng tại các mức giá tốt nhất, nghiêng về phía "
        "có độ sâu mỏng hơn; dùng để ước lượng giá trong thời gian rất ngắn.",
        "p = (P_ask·Q_bid + P_bid·Q_ask) / (Q_bid + Q_ask)",
        "mid_price order_imbalance",
    ),
    _t(
        "limit_order_book",
        "microstructure",
        "Limit order book",
        "Sổ lệnh giới hạn",
        "The list of resting buy and sell limit orders at each price level, matched by "
        "price-time priority on most exchanges.",
        "Danh sách các lệnh giới hạn mua và bán đang chờ ở từng mức giá, được khớp theo ưu "
        "tiên giá rồi đến thời gian ở hầu hết các sàn.",
        "",
        "limit_order market_order queue_position",
    ),
    _t(
        "limit_order",
        "microstructure",
        "Limit order",
        "Lệnh giới hạn (LO)",
        "An order to trade at a stated price or better; it may rest in the book unfilled.",
        "Lệnh giao dịch ở mức giá đã nêu hoặc tốt hơn; lệnh có thể nằm chờ trong sổ mà chưa "
        "được khớp.",
        "",
        "market_order limit_order_book",
    ),
    _t(
        "market_order",
        "microstructure",
        "Market order",
        "Lệnh thị trường",
        "An order to trade immediately at the best available prices; it pays the spread and "
        "may walk the book.",
        "Lệnh giao dịch ngay tại các mức giá tốt nhất đang có; lệnh này trả chênh lệch mua-bán "
        "và có thể quét qua nhiều mức giá.",
        "",
        "limit_order slippage",
    ),
    _t(
        "slippage",
        "microstructure",
        "Slippage",
        "Trượt giá",
        "The difference between the expected price of a trade and the price it actually achieved.",
        "Chênh lệch giữa giá kỳ vọng của một giao dịch và giá thực tế khớp được.",
        "",
        "market_impact implementation_shortfall transaction_cost",
    ),
    _t(
        "market_impact",
        "microstructure",
        "Market impact",
        "Tác động thị trường",
        "The price movement caused by one's own trading. Empirically it often grows roughly "
        "with the square root of order size relative to daily volume.",
        "Biến động giá do chính hoạt động giao dịch của mình gây ra. Theo quan sát thực nghiệm, "
        "nó thường tăng xấp xỉ theo căn bậc hai của quy mô lệnh so với khối lượng ngày.",
        "ΔP ≈ Y·σ·√(Q / V)",
        "slippage participation_rate liquidity_risk",
    ),
    _t(
        "order_imbalance",
        "microstructure",
        "Order imbalance",
        "Mất cân bằng sổ lệnh",
        "The relative difference between buy-side and sell-side quantity at the top of the "
        "book or in executed trades; it carries short-term information about price moves.",
        "Chênh lệch tương đối giữa khối lượng bên mua và bên bán ở đầu sổ lệnh hoặc trong các "
        "giao dịch đã khớp; mang thông tin ngắn hạn về hướng giá.",
        "I = (Q_bid − Q_ask) / (Q_bid + Q_ask)",
        "micro_price limit_order_book",
    ),
    _t(
        "vwap",
        "microstructure",
        "VWAP",
        "Giá bình quân theo khối lượng (VWAP)",
        "The volume-weighted average price over a period, often used as an execution benchmark.",
        "Giá bình quân gia quyền theo khối lượng trong một khoảng thời gian, thường dùng làm "
        "mốc đánh giá chất lượng thực thi.",
        "VWAP = Σ pᵢqᵢ / Σ qᵢ",
        "twap implementation_shortfall",
    ),
    _t(
        "twap",
        "microstructure",
        "TWAP",
        "Giá bình quân theo thời gian (TWAP)",
        "The time-weighted average price; a TWAP schedule splits an order into equal slices "
        "over equal time intervals.",
        "Giá bình quân gia quyền theo thời gian; lịch TWAP chia một lệnh lớn thành các phần "
        "bằng nhau trong các khoảng thời gian bằng nhau.",
        "",
        "vwap participation_rate",
    ),
    _t(
        "participation_rate",
        "microstructure",
        "Participation rate",
        "Tỷ lệ tham gia",
        "The share of market volume that an execution algorithm takes while it works an order.",
        "Phần khối lượng thị trường mà thuật toán thực thi chiếm khi xử lý một lệnh.",
        "ρ = khối lượng của mình / khối lượng thị trường",
        "market_impact twap",
    ),
    _t(
        "implementation_shortfall",
        "microstructure",
        "Implementation shortfall",
        "Chênh lệch thực thi (implementation shortfall)",
        "The difference between the paper return of a decision price and the return actually "
        "obtained after costs, delay and impact.",
        "Chênh lệch giữa lợi suất trên giấy theo giá lúc ra quyết định và lợi suất thực nhận "
        "sau chi phí, độ trễ và tác động giá.",
        "",
        "slippage vwap transaction_cost",
    ),
    _t(
        "queue_position",
        "microstructure",
        "Queue position",
        "Vị trí trong hàng chờ",
        "Where a resting limit order stands among others at the same price; under "
        "price-time priority, earlier orders fill first.",
        "Vị trí của một lệnh giới hạn đang chờ so với các lệnh khác cùng mức giá; theo ưu tiên "
        "giá-thời gian, lệnh đến trước được khớp trước.",
        "",
        "limit_order_book limit_order",
    ),
    _t(
        "adverse_selection",
        "microstructure",
        "Adverse selection",
        "Lựa chọn bất lợi",
        "The risk that a resting order is filled mainly when better-informed traders know "
        "the price is about to move against it.",
        "Rủi ro một lệnh đang chờ chủ yếu bị khớp khi các nhà giao dịch có nhiều thông tin hơn "
        "biết giá sắp đi ngược lại phía lệnh đó.",
        "",
        "bid_ask_spread order_imbalance",
    ),
    _t(
        "auction",
        "microstructure",
        "Call auction",
        "Đấu giá định kỳ",
        "A matching method that collects orders for a period and executes them at one "
        "price, the one that maximises matched volume.",
        "Phương thức khớp lệnh gom lệnh trong một khoảng thời gian rồi khớp tất cả tại một "
        "mức giá, là mức giá cho khối lượng khớp lớn nhất.",
        "",
        "ato_atc continuous_session",
    ),
    _t(
        "transaction_cost",
        "microstructure",
        "Transaction cost",
        "Chi phí giao dịch",
        "All costs of trading: commissions, taxes, spread, slippage and market impact.",
        "Toàn bộ chi phí khi giao dịch: phí môi giới, thuế, chênh lệch mua-bán, trượt giá "
        "và tác động thị trường.",
        "",
        "slippage bid_ask_spread turnover",
    ),
    _t(
        "liquidity",
        "microstructure",
        "Liquidity",
        "Thanh khoản",
        "How easily an asset can be traded in size without a large price change; reflected "
        "in spread, depth and volume.",
        "Mức độ dễ dàng giao dịch một tài sản với khối lượng lớn mà giá ít thay đổi; thể hiện "
        "qua chênh lệch mua-bán, độ sâu sổ lệnh và khối lượng.",
        "",
        "bid_ask_spread liquidity_risk",
    ),
)

_DERIVATIVES = (
    _t(
        "call_option",
        "derivatives",
        "Call option",
        "Quyền chọn mua",
        "A contract giving the right, not the duty, to buy the underlying at the strike price "
        "on or before expiry.",
        "Hợp đồng cho người nắm giữ quyền, không phải nghĩa vụ, mua tài sản cơ sở theo giá thực "
        "hiện vào hoặc trước ngày đáo hạn.",
        "Payoff = max(S_T − K, 0)",
        "put_option strike black_scholes",
    ),
    _t(
        "put_option",
        "derivatives",
        "Put option",
        "Quyền chọn bán",
        "A contract giving the right, not the duty, to sell the underlying at the strike "
        "price on or before expiry.",
        "Hợp đồng cho người nắm giữ quyền, không phải nghĩa vụ, bán tài sản cơ sở theo giá "
        "thực hiện vào hoặc trước ngày đáo hạn.",
        "Payoff = max(K − S_T, 0)",
        "call_option put_call_parity",
    ),
    _t(
        "strike",
        "derivatives",
        "Strike price",
        "Giá thực hiện",
        "The fixed price at which an option holder may buy or sell the underlying.",
        "Mức giá cố định mà người nắm giữ quyền chọn được mua hoặc bán tài sản cơ sở.",
        "",
        "call_option moneyness",
    ),
    _t(
        "moneyness",
        "derivatives",
        "Moneyness",
        "Trạng thái giá trị (moneyness)",
        "The position of the underlying price relative to the strike; commonly measured by "
        "S/K or ln(K/F).",
        "Vị trí của giá tài sản cơ sở so với giá thực hiện; thường đo bằng S/K hoặc ln(K/F).",
        "m = ln(K / F)",
        "strike volatility_smile",
    ),
    _t(
        "black_scholes",
        "derivatives",
        "Black-Scholes model",
        "Mô hình Black-Scholes",
        "A closed-form price for European options on an asset with constant volatility and "
        "no jumps, with continuous hedging assumed.",
        "Công thức đóng định giá quyền chọn kiểu châu Âu trên tài sản có độ biến động không đổi "
        "và không có bước nhảy, với giả định phòng ngừa liên tục.",
        "C = S·N(d₁) − K·e^(−rT)·N(d₂)",
        "implied_volatility put_call_parity delta",
    ),
    _t(
        "implied_volatility",
        "derivatives",
        "Implied volatility",
        "Độ biến động ngầm định",
        "The volatility that, put in an option pricing model, reproduces the observed option "
        "price.",
        "Độ biến động mà khi đưa vào mô hình định giá quyền chọn sẽ cho ra đúng giá quan sát "
        "được trên thị trường.",
        "",
        "black_scholes volatility_smile vega",
    ),
    _t(
        "volatility_smile",
        "derivatives",
        "Volatility smile",
        "Nụ cười biến động",
        "The pattern of implied volatility across strikes at one expiry; its shape shows that "
        "Black-Scholes assumptions do not fully hold.",
        "Hình dạng của độ biến động ngầm định theo các giá thực hiện ở cùng một kỳ đáo hạn; "
        "hình dạng này cho thấy các giả định của Black-Scholes không hoàn toàn đúng.",
        "",
        "implied_volatility moneyness",
    ),
    _t(
        "delta",
        "derivatives",
        "Delta",
        "Delta",
        "The sensitivity of an option price to a small change in the underlying price.",
        "Độ nhạy của giá quyền chọn với một thay đổi nhỏ của giá tài sản cơ sở.",
        "Δ = ∂V / ∂S",
        "gamma hedge_ratio",
    ),
    _t(
        "gamma",
        "derivatives",
        "Gamma",
        "Gamma",
        "The rate of change of delta with the underlying price; the curvature of the option value.",
        "Tốc độ thay đổi của delta theo giá tài sản cơ sở; độ cong của giá trị quyền chọn.",
        "Γ = ∂²V / ∂S²",
        "delta theta",
    ),
    _t(
        "vega",
        "derivatives",
        "Vega",
        "Vega",
        "The sensitivity of an option price to a change in implied volatility.",
        "Độ nhạy của giá quyền chọn với thay đổi của độ biến động ngầm định.",
        "𝒱 = ∂V / ∂σ",
        "implied_volatility gamma",
    ),
    _t(
        "theta",
        "derivatives",
        "Theta",
        "Theta",
        "The change in an option value as time passes, other inputs fixed (time decay).",
        "Mức thay đổi giá trị quyền chọn khi thời gian trôi qua, các yếu tố khác giữ nguyên "
        "(hao mòn theo thời gian).",
        "Θ = ∂V / ∂t",
        "gamma vega",
    ),
    _t(
        "put_call_parity",
        "derivatives",
        "Put-call parity",
        "Ngang giá quyền chọn mua-bán",
        "A no-arbitrage relation between European call and put prices with the same strike "
        "and expiry.",
        "Quan hệ phi chênh lệch giá giữa giá quyền chọn mua và quyền chọn bán kiểu châu Âu "
        "cùng giá thực hiện và kỳ đáo hạn.",
        "C − P = S − K·e^(−rT)",
        "call_option put_option black_scholes",
    ),
    _t(
        "futures",
        "derivatives",
        "Futures contract",
        "Hợp đồng tương lai",
        "A standardised contract to trade an asset or index value at a set date, "
        "marked to market daily.",
        "Hợp đồng chuẩn hóa về việc giao dịch một tài sản hoặc giá trị chỉ số vào một ngày xác "
        "định, được tính lại theo giá thị trường mỗi ngày.",
        "",
        "mark_to_market basis margin_requirement",
    ),
    _t(
        "basis",
        "derivatives",
        "Basis",
        "Basis (chênh lệch giá cơ sở)",
        "The difference between the futures price and the spot price of the underlying; it "
        "converges to zero at expiry.",
        "Chênh lệch giữa giá hợp đồng tương lai và giá giao ngay của tài sản cơ sở; hội tụ "
        "về không khi đáo hạn.",
        "b = F − S",
        "futures vn30f",
    ),
    _t(
        "mark_to_market",
        "derivatives",
        "Mark to market",
        "Tính lại theo giá thị trường",
        "Revaluing a position at current prices; for futures, gains and losses are settled "
        "in cash every day.",
        "Định giá lại vị thế theo giá hiện hành; với hợp đồng tương lai, lãi lỗ được thanh "
        "toán bằng tiền mỗi ngày.",
        "",
        "futures margin_requirement",
    ),
    _t(
        "margin_requirement",
        "derivatives",
        "Margin requirement",
        "Yêu cầu ký quỹ",
        "The collateral a clearing house or broker requires to hold a leveraged position; "
        "falling below the maintenance level triggers a margin call.",
        "Tài sản đảm bảo mà tổ chức thanh toán hoặc công ty môi giới yêu cầu để duy trì một vị "
        "thế có đòn bẩy; xuống dưới mức duy trì sẽ bị gọi bổ sung ký quỹ.",
        "",
        "leverage futures",
    ),
    _t(
        "hedge_ratio",
        "derivatives",
        "Hedge ratio",
        "Tỷ lệ phòng ngừa",
        "The size of the offsetting position per unit of exposure; the minimum-variance "
        "ratio is a regression slope.",
        "Quy mô của vị thế đối ứng trên mỗi đơn vị phơi nhiễm; tỷ lệ phương sai nhỏ nhất chính "
        "là một hệ số góc hồi quy.",
        "h* = Cov(ΔS, ΔF) / Var(ΔF)",
        "delta beta",
    ),
)

_PORTFOLIO = (
    _t(
        "mean_variance",
        "portfolio",
        "Mean-variance optimisation",
        "Tối ưu hóa trung bình-phương sai",
        "Choosing portfolio weights to trade expected return against variance. It is very "
        "sensitive to estimation error in the inputs.",
        "Chọn tỷ trọng danh mục để cân bằng giữa lợi suất kỳ vọng và phương sai. Phương pháp "
        "này rất nhạy với sai số khi ước lượng các đầu vào.",
        "min wᵀΣw − λ·μᵀw",
        "efficient_frontier covariance_shrinkage",
    ),
    _t(
        "efficient_frontier",
        "portfolio",
        "Efficient frontier",
        "Đường biên hiệu quả",
        "The set of portfolios with the lowest variance for each level of expected return.",
        "Tập hợp các danh mục có phương sai thấp nhất ứng với từng mức lợi suất kỳ vọng.",
        "",
        "mean_variance",
    ),
    _t(
        "risk_parity",
        "portfolio",
        "Risk parity",
        "Cân bằng rủi ro (risk parity)",
        "An allocation in which each asset contributes the same share of total portfolio risk.",
        "Cách phân bổ trong đó mỗi tài sản đóng góp cùng một phần vào tổng rủi ro của danh mục.",
        "wᵢ(Σw)ᵢ = wⱼ(Σw)ⱼ",
        "diversification volatility_targeting",
    ),
    _t(
        "diversification",
        "portfolio",
        "Diversification",
        "Đa dạng hóa",
        "Spreading capital over assets whose returns are not perfectly correlated so that "
        "total volatility is lower than the average of the parts.",
        "Phân tán vốn vào các tài sản có lợi suất không tương quan hoàn toàn để độ biến động "
        "chung thấp hơn mức trung bình của từng phần.",
        "",
        "correlation risk_parity",
    ),
    _t(
        "rebalancing",
        "portfolio",
        "Rebalancing",
        "Tái cân bằng danh mục",
        "Trading back to target weights after prices move; it controls drift but creates "
        "turnover and costs.",
        "Giao dịch để đưa tỷ trọng về mục tiêu sau khi giá biến động; giúp kiểm soát độ lệch "
        "nhưng tạo ra vòng quay vốn và chi phí.",
        "",
        "turnover transaction_cost",
    ),
    _t(
        "turnover",
        "portfolio",
        "Turnover",
        "Vòng quay danh mục",
        "The fraction of the portfolio traded over a period, a driver of transaction costs.",
        "Tỷ lệ danh mục được giao dịch trong một kỳ, là yếu tố quyết định chi phí giao dịch.",
        "TO = ½ Σ |wᵢ,ₜ − wᵢ,ₜ₋₁|",
        "rebalancing transaction_cost",
    ),
    _t(
        "factor_exposure",
        "portfolio",
        "Factor exposure",
        "Mức phơi nhiễm nhân tố",
        "A portfolio's loading on a systematic factor such as market, size, value or momentum.",
        "Hệ số của danh mục trên một nhân tố hệ thống như thị trường, quy mô, giá trị hay "
        "động lượng.",
        "",
        "beta alpha",
    ),
    _t(
        "covariance_shrinkage",
        "portfolio",
        "Covariance shrinkage",
        "Co rút ma trận hiệp phương sai",
        "Blending the noisy sample covariance matrix with a structured target to reduce "
        "estimation error, as in Ledoit-Wolf.",
        "Pha trộn ma trận hiệp phương sai mẫu nhiều nhiễu với một ma trận mục tiêu có cấu trúc "
        "để giảm sai số ước lượng, như phương pháp Ledoit-Wolf.",
        "Σ̂ = δF + (1 − δ)S",
        "covariance mean_variance",
    ),
    _t(
        "kelly_criterion",
        "portfolio",
        "Kelly criterion",
        "Tiêu chí Kelly",
        "The bet fraction that maximises the expected log growth of capital. Full Kelly is "
        "very sensitive to errors in the edge, so fractions of it are common.",
        "Tỷ lệ vốn cho mỗi lần đặt cược làm tối đa tăng trưởng logarit kỳ vọng của vốn. "
        "Kelly đầy đủ rất nhạy với sai số khi ước lượng lợi thế, nên thường dùng một phần của nó.",
        "f* = (μ − r) / σ²",
        "position_sizing leverage",
    ),
    _t(
        "volatility_targeting",
        "portfolio",
        "Volatility targeting",
        "Nhắm mục tiêu biến động",
        "Scaling exposure inversely to forecast volatility so that portfolio risk stays near "
        "a chosen level.",
        "Điều chỉnh mức phơi nhiễm tỷ lệ nghịch với độ biến động dự báo để rủi ro danh mục "
        "luôn gần một mức đã chọn.",
        "w = σ_mục tiêu / σ̂",
        "position_sizing risk_parity",
    ),
    _t(
        "position_sizing",
        "portfolio",
        "Position sizing",
        "Xác định quy mô vị thế",
        "The rule that sets how much capital goes into one position, for example from "
        "volatility, a risk budget or a Kelly fraction.",
        "Quy tắc quyết định lượng vốn đưa vào một vị thế, chẳng hạn dựa trên độ biến động, "
        "ngân sách rủi ro hoặc một phần của Kelly.",
        "",
        "kelly_criterion volatility_targeting",
    ),
    _t(
        "hierarchical_risk_parity",
        "portfolio",
        "Hierarchical risk parity",
        "Cân bằng rủi ro phân cấp (HRP)",
        "A method that clusters assets by correlation and splits risk down the tree, avoiding "
        "inversion of the covariance matrix.",
        "Phương pháp gom nhóm tài sản theo tương quan rồi phân chia rủi ro dọc theo cây phân "
        "cấp, không cần nghịch đảo ma trận hiệp phương sai.",
        "",
        "risk_parity covariance",
    ),
    _t(
        "gross_exposure",
        "portfolio",
        "Gross exposure",
        "Mức phơi nhiễm gộp",
        "The sum of the absolute values of long and short positions as a share of capital.",
        "Tổng giá trị tuyệt đối của các vị thế mua và bán khống tính theo tỷ lệ vốn.",
        "Gross = Σ |wᵢ|",
        "net_exposure leverage",
    ),
    _t(
        "net_exposure",
        "portfolio",
        "Net exposure",
        "Mức phơi nhiễm ròng",
        "Long exposure minus short exposure as a share of capital; zero for a dollar-neutral "
        "portfolio.",
        "Mức phơi nhiễm vị thế mua trừ vị thế bán khống tính theo tỷ lệ vốn; bằng không với "
        "danh mục trung lập về giá trị.",
        "Net = Σ wᵢ",
        "gross_exposure",
    ),
)

_STATISTICS = (
    _t(
        "stationarity",
        "statistics",
        "Stationarity",
        "Tính dừng",
        "A series is (weakly) stationary when its mean, variance and autocovariances do not "
        "depend on time. Prices usually are not; returns often are close.",
        "Chuỗi dừng (yếu) khi trung bình, phương sai và tự hiệp phương sai không phụ thuộc "
        "thời gian. Giá thường không dừng, còn lợi suất thì thường gần dừng.",
        "",
        "adf_test autocorrelation",
    ),
    _t(
        "adf_test",
        "statistics",
        "Augmented Dickey-Fuller test",
        "Kiểm định ADF",
        "A test whose null hypothesis is that a series has a unit root, that is, is not "
        "stationary; a small p-value rejects it.",
        "Kiểm định có giả thuyết không là chuỗi có nghiệm đơn vị, tức không dừng; "
        "giá trị p nhỏ thì bác bỏ giả thuyết đó.",
        "Δyₜ = α + γyₜ₋₁ + Σδᵢ Δyₜ₋ᵢ + εₜ",
        "stationarity cointegration p_value",
    ),
    _t(
        "autocorrelation",
        "statistics",
        "Autocorrelation",
        "Tự tương quan",
        "The correlation of a series with its own lagged values. The Ljung-Box test checks "
        "many lags jointly.",
        "Tương quan của một chuỗi với chính các giá trị trễ của nó. Kiểm định Ljung-Box kiểm "
        "tra đồng thời nhiều độ trễ.",
        "ρ(k) = Cov(rₜ, rₜ₋ₖ) / Var(rₜ)",
        "stationarity mean_reversion",
    ),
    _t(
        "cointegration",
        "statistics",
        "Cointegration",
        "Đồng tích hợp",
        "Two or more non-stationary series are cointegrated when a linear combination is "
        "stationary; the basis of many pairs-trading studies.",
        "Hai hay nhiều chuỗi không dừng là đồng tích hợp khi có một tổ hợp tuyến tính dừng; "
        "là cơ sở của nhiều nghiên cứu giao dịch cặp.",
        "zₜ = yₜ − βxₜ ∼ I(0)",
        "adf_test mean_reversion",
    ),
    _t(
        "mean_reversion",
        "statistics",
        "Mean reversion",
        "Hồi quy về trung bình",
        "The tendency of a series to move back toward a long-run level. It may not persist "
        "out of sample.",
        "Xu hướng của một chuỗi quay về mức dài hạn. Xu hướng này có thể không còn ngoài mẫu.",
        "",
        "ornstein_uhlenbeck cointegration",
    ),
    _t(
        "ornstein_uhlenbeck",
        "statistics",
        "Ornstein-Uhlenbeck process",
        "Quá trình Ornstein-Uhlenbeck",
        "A continuous mean-reverting process with speed θ toward level μ; half-life of a "
        "shock is ln 2 / θ.",
        "Quá trình liên tục hồi quy về trung bình với tốc độ θ về mức μ; thời gian bán rã của "
        "một cú sốc là ln 2 / θ.",
        "dX = θ(μ − X)dt + σ dW",
        "mean_reversion",
    ),
    _t(
        "heteroskedasticity",
        "statistics",
        "Heteroskedasticity",
        "Phương sai thay đổi",
        "Variance of the errors that changes over time or with the regressors; financial "
        "returns show it as volatility clustering.",
        "Phương sai của sai số thay đổi theo thời gian hoặc theo biến giải thích; lợi suất tài "
        "chính thể hiện qua hiện tượng biến động tụ cụm.",
        "",
        "garch volatility",
    ),
    _t(
        "p_value",
        "statistics",
        "p-value",
        "Giá trị p",
        "The probability, under the null hypothesis, of a result at least as extreme as the "
        "one observed. It is not the probability that the null is true.",
        "Xác suất, khi giả thuyết không đúng, thu được kết quả ít nhất cực đoan như kết quả đã "
        "quan sát. Đó không phải xác suất để giả thuyết không là đúng.",
        "",
        "multiple_testing confidence_interval",
    ),
    _t(
        "confidence_interval",
        "statistics",
        "Confidence interval",
        "Khoảng tin cậy",
        "A range computed so that, over repeated samples, a stated share (for example 95%) "
        "of such ranges contains the true parameter.",
        "Khoảng giá trị được tính sao cho qua nhiều mẫu lặp lại, một tỷ lệ nhất định "
        "(chẳng hạn 95%) các khoảng như vậy chứa tham số thật.",
        "x̄ ± z·s/√n",
        "bootstrap p_value",
    ),
    _t(
        "bootstrap",
        "statistics",
        "Bootstrap",
        "Bootstrap",
        "Resampling the data with replacement to approximate the sampling distribution of a "
        "statistic; block versions keep serial dependence.",
        "Lấy mẫu lại có hoàn lại từ dữ liệu để xấp xỉ phân phối mẫu của một thống kê; các biến "
        "thể theo khối giữ lại được sự phụ thuộc theo thời gian.",
        "",
        "confidence_interval p_value",
    ),
    _t(
        "multiple_testing",
        "statistics",
        "Multiple testing",
        "Kiểm định đa giả thuyết",
        "Running many tests inflates false positives; corrections such as Bonferroni or "
        "false-discovery-rate control account for the number of tests.",
        "Chạy nhiều kiểm định làm tăng số kết quả dương tính giả; các hiệu chỉnh như Bonferroni "
        "hay kiểm soát tỷ lệ phát hiện sai (FDR) tính đến số lượng kiểm định.",
        "α_Bonferroni = α / m",
        "p_value data_snooping",
    ),
    _t(
        "kalman_filter",
        "statistics",
        "Kalman filter",
        "Bộ lọc Kalman",
        "A recursive estimator of a hidden state in a linear-Gaussian model, updating the "
        "estimate as each observation arrives.",
        "Bộ ước lượng đệ quy của trạng thái ẩn trong mô hình tuyến tính-Gauss, cập nhật ước "
        "lượng mỗi khi có quan sát mới.",
        "x̂ₜ = x̂ₜ|ₜ₋₁ + Kₜ(yₜ − Hx̂ₜ|ₜ₋₁)",
        "hedge_ratio hidden_markov_model",
    ),
    _t(
        "hidden_markov_model",
        "statistics",
        "Hidden Markov model",
        "Mô hình Markov ẩn",
        "A model in which an unobserved state follows a Markov chain and each state emits "
        "observations from its own distribution; used for market regimes.",
        "Mô hình trong đó một trạng thái không quan sát được tuân theo chuỗi Markov và mỗi trạng "
        "thái sinh ra quan sát từ phân phối riêng; được dùng để mô tả các chế độ thị trường.",
        "",
        "market_regime kalman_filter",
    ),
    _t(
        "market_regime",
        "statistics",
        "Market regime",
        "Chế độ thị trường",
        "A period with stable statistical behaviour, for example low or high volatility; "
        "regimes are inferred, not directly observed.",
        "Giai đoạn có hành vi thống kê ổn định, chẳng hạn biến động thấp hoặc cao; "
        "chế độ được suy ra chứ không quan sát trực tiếp.",
        "",
        "hidden_markov_model volatility",
    ),
    _t(
        "extreme_value_theory",
        "statistics",
        "Extreme value theory",
        "Lý thuyết giá trị cực trị",
        "Statistics of the largest outcomes; the peaks-over-threshold method fits a "
        "generalised Pareto distribution to losses beyond a high threshold.",
        "Thống kê về các kết quả lớn nhất; phương pháp vượt ngưỡng khớp phân phối Pareto tổng "
        "quát cho các khoản lỗ vượt một ngưỡng cao.",
        "",
        "tail_risk expected_shortfall",
    ),
    _t(
        "copula",
        "statistics",
        "Copula",
        "Hàm copula",
        "A function that joins marginal distributions into a joint distribution, separating "
        "each variable's behaviour from their dependence, including tail dependence.",
        "Hàm ghép các phân phối biên thành phân phối đồng thời, tách hành vi riêng của từng biến "
        "khỏi cấu trúc phụ thuộc, kể cả phụ thuộc ở đuôi.",
        "F(x, y) = C(Fₓ(x), Fᵧ(y))",
        "correlation tail_risk",
    ),
    _t(
        "conformal_prediction",
        "statistics",
        "Conformal prediction",
        "Dự báo conformal",
        "A distribution-free way to build prediction intervals with a target coverage, "
        "adjusted online when the data drift.",
        "Cách xây dựng khoảng dự báo có độ phủ mục tiêu mà không cần giả định phân phối, "
        "được điều chỉnh trực tuyến khi dữ liệu trôi.",
        "",
        "confidence_interval var",
    ),
)

_RESEARCH = (
    _t(
        "backtest",
        "research-methods",
        "Backtest",
        "Kiểm thử ngược (backtest)",
        "A simulation of a rule on historical data. A good result may come from luck or "
        "overfitting and does not forecast future performance.",
        "Mô phỏng một quy tắc trên dữ liệu lịch sử. Kết quả tốt có thể do may mắn hoặc quá khớp, "
        "và không dự báo hiệu quả trong tương lai.",
        "",
        "overfitting out_of_sample look_ahead_bias",
    ),
    _t(
        "look_ahead_bias",
        "research-methods",
        "Look-ahead bias",
        "Sai lệch nhìn trước",
        "Using information in a test that would not have been available at the decision "
        "time, such as restated financials or the day's close.",
        "Dùng trong kiểm thử thông tin mà tại thời điểm ra quyết định chưa thể có, chẳng hạn "
        "báo cáo tài chính đã điều chỉnh hoặc giá đóng cửa của chính ngày đó.",
        "",
        "point_in_time backtest",
    ),
    _t(
        "survivorship_bias",
        "research-methods",
        "Survivorship bias",
        "Sai lệch sống sót",
        "Bias from studying only assets that still exist, leaving out delisted or failed "
        "ones, which overstates past performance.",
        "Sai lệch do chỉ nghiên cứu các tài sản còn tồn tại, bỏ qua những tài sản đã hủy niêm "
        "yết hoặc thất bại, làm hiệu quả quá khứ bị phóng đại.",
        "",
        "backtest point_in_time",
    ),
    _t(
        "point_in_time",
        "research-methods",
        "Point-in-time data",
        "Dữ liệu tại thời điểm (point-in-time)",
        "Data stored as it was known on each date, including later revisions as separate "
        "versions, so that tests do not see the future.",
        "Dữ liệu được lưu đúng như đã biết vào từng ngày, các lần điều chỉnh sau đó là phiên bản "
        "riêng, để kiểm thử không nhìn thấy tương lai.",
        "",
        "look_ahead_bias survivorship_bias",
    ),
    _t(
        "overfitting",
        "research-methods",
        "Overfitting",
        "Quá khớp (overfitting)",
        "Fitting noise in the sample so that results do not hold on new data; more tuned "
        "parameters and more tried variants raise the risk.",
        "Mô hình khớp cả nhiễu trong mẫu nên kết quả không đứng vững trên dữ liệu mới; "
        "càng nhiều tham số được chỉnh và biến thể được thử thì rủi ro càng cao.",
        "",
        "data_snooping out_of_sample pbo",
    ),
    _t(
        "data_snooping",
        "research-methods",
        "Data snooping",
        "Soi dữ liệu (data snooping)",
        "Reusing one dataset to try many ideas until one looks good; the best result is then "
        "biased upward. Reality Check and SPA tests adjust for it.",
        "Dùng đi dùng lại một bộ dữ liệu để thử nhiều ý tưởng cho đến khi có kết quả đẹp; "
        "kết quả tốt nhất khi đó bị chệch lên. Các kiểm định Reality Check và SPA hiệu chỉnh "
        "cho vấn đề này.",
        "",
        "overfitting multiple_testing deflated_sharpe",
    ),
    _t(
        "out_of_sample",
        "research-methods",
        "Out-of-sample test",
        "Kiểm tra ngoài mẫu",
        "Evaluation on data not used to build or tune the model; it is only informative if "
        "it was not reused for tuning.",
        "Đánh giá trên dữ liệu không dùng để xây dựng hay tinh chỉnh mô hình; chỉ có giá trị "
        "nếu dữ liệu đó không bị dùng lại để chỉnh tham số.",
        "",
        "walk_forward overfitting",
    ),
    _t(
        "walk_forward",
        "research-methods",
        "Walk-forward analysis",
        "Phân tích walk-forward",
        "Repeatedly fitting on a past window and testing on the next one, rolling forward in "
        "time, so every test period is out of sample.",
        "Lặp lại việc khớp mô hình trên một cửa sổ quá khứ rồi kiểm tra trên đoạn kế tiếp, "
        "trượt dần theo thời gian, nên mọi kỳ kiểm tra đều nằm ngoài mẫu.",
        "",
        "out_of_sample purged_cv",
    ),
    _t(
        "purged_cv",
        "research-methods",
        "Purged cross-validation",
        "Kiểm định chéo có loại bỏ (purged CV)",
        "Cross-validation for time series that removes training samples whose labels overlap "
        "the test period, plus an embargo after it, to prevent leakage.",
        "Kiểm định chéo cho chuỗi thời gian, loại các mẫu huấn luyện có nhãn chồng lấn với kỳ "
        "kiểm tra và thêm khoảng cách ly sau đó để tránh rò rỉ thông tin.",
        "",
        "walk_forward look_ahead_bias",
    ),
    _t(
        "pbo",
        "research-methods",
        "Probability of backtest overfitting",
        "Xác suất quá khớp của backtest (PBO)",
        "The probability that the strategy ranked best in-sample ranks below the median "
        "out-of-sample, estimated with combinatorially symmetric cross-validation.",
        "Xác suất để chiến lược xếp hạng tốt nhất trong mẫu lại xếp dưới trung vị ngoài mẫu, "
        "được ước lượng bằng kiểm định chéo tổ hợp đối xứng.",
        "",
        "overfitting data_snooping",
    ),
    _t(
        "event_study",
        "research-methods",
        "Event study",
        "Nghiên cứu sự kiện",
        "A method that measures abnormal returns around an event date against what a "
        "benchmark model predicts.",
        "Phương pháp đo lợi suất bất thường quanh ngày xảy ra sự kiện so với mức mà mô hình "
        "chuẩn dự đoán.",
        "AR = r − (α + β·r_m)",
        "alpha excess_return",
    ),
    _t(
        "signal_decay",
        "research-methods",
        "Signal decay",
        "Suy giảm tín hiệu",
        "The fall of a signal's predictive power as the horizon grows or as other traders "
        "learn the same pattern.",
        "Sự giảm sức dự báo của một tín hiệu khi kỳ hạn dài ra hoặc khi nhiều nhà giao dịch "
        "khác cùng nhận ra quy luật đó.",
        "",
        "overfitting capacity",
    ),
    _t(
        "capacity",
        "research-methods",
        "Strategy capacity",
        "Sức chứa của chiến lược",
        "The amount of capital a strategy can run before costs and market impact remove its edge.",
        "Lượng vốn tối đa mà một chiến lược có thể vận hành trước khi chi phí và tác động thị "
        "trường xóa hết lợi thế.",
        "",
        "market_impact transaction_cost",
    ),
    _t(
        "paper_trading",
        "research-methods",
        "Paper trading",
        "Giao dịch giả lập",
        "Running a strategy on live data with simulated orders and no real money, to check "
        "the pipeline. Fills are modelled, so it is not live execution.",
        "Chạy chiến lược trên dữ liệu thời gian thực với lệnh mô phỏng, không dùng tiền thật, "
        "để kiểm tra quy trình. Việc khớp lệnh chỉ là mô hình hóa nên không phải thực thi thật.",
        "",
        "backtest slippage",
    ),
)

_FUND = (
    _t(
        "nav",
        "fund",
        "Net asset value (NAV)",
        "Giá trị tài sản ròng (NAV)",
        "Total assets of a fund minus its liabilities; divided by units outstanding it gives "
        "the NAV per unit.",
        "Tổng tài sản của quỹ trừ đi nợ phải trả; chia cho số đơn vị quỹ đang lưu hành sẽ ra "
        "NAV mỗi đơn vị.",
        "NAV/đơn vị = (Tài sản − Nợ) / số đơn vị",
        "aum",
    ),
    _t(
        "aum",
        "fund",
        "Assets under management (AUM)",
        "Tài sản quản lý (AUM)",
        "The market value of the assets a manager runs on behalf of investors.",
        "Giá trị thị trường của các tài sản mà nhà quản lý điều hành thay cho nhà đầu tư.",
        "",
        "nav capacity",
    ),
    _t(
        "management_fee",
        "fund",
        "Management fee",
        "Phí quản lý",
        "A fixed annual percentage of fund assets charged whatever the performance.",
        "Khoản phí cố định hằng năm tính theo phần trăm tài sản quỹ, thu bất kể kết quả đầu tư.",
        "",
        "performance_fee nav",
    ),
    _t(
        "performance_fee",
        "fund",
        "Performance fee",
        "Phí thưởng hiệu quả",
        "A share of fund profits above a hurdle or high-water mark paid to the manager.",
        "Một phần lợi nhuận của quỹ vượt ngưỡng chuẩn hoặc vượt đỉnh giá trị cũ, trả cho nhà "
        "quản lý.",
        "",
        "high_water_mark hurdle_rate management_fee",
    ),
    _t(
        "high_water_mark",
        "fund",
        "High-water mark",
        "Mức đỉnh giá trị (high-water mark)",
        "The highest NAV per unit reached so far; a performance fee is charged only on gains "
        "above it.",
        "NAV mỗi đơn vị cao nhất đã đạt được; phí thưởng hiệu quả chỉ tính trên phần lãi vượt "
        "mức này.",
        "",
        "performance_fee drawdown",
    ),
    _t(
        "hurdle_rate",
        "fund",
        "Hurdle rate",
        "Ngưỡng lợi suất tối thiểu (hurdle)",
        "The minimum return a fund must earn before a performance fee applies.",
        "Lợi suất tối thiểu mà quỹ phải đạt trước khi áp dụng phí thưởng hiệu quả.",
        "",
        "performance_fee",
    ),
    _t(
        "equalization",
        "fund",
        "Equalisation",
        "Cơ chế cân bằng (equalisation)",
        "An accounting method that gives investors who join at different times a fair share "
        "of the performance fee.",
        "Phương pháp kế toán bảo đảm các nhà đầu tư tham gia vào những thời điểm khác nhau chịu "
        "phần phí thưởng hiệu quả công bằng.",
        "",
        "performance_fee nav",
    ),
    _t(
        "redemption",
        "fund",
        "Redemption",
        "Mua lại đơn vị quỹ",
        "An investor's request to withdraw money from a fund at the NAV of a stated dealing "
        "date; large redemptions can force asset sales.",
        "Yêu cầu của nhà đầu tư rút tiền khỏi quỹ theo NAV của ngày giao dịch quy định; "
        "lượng rút lớn có thể buộc quỹ phải bán tài sản.",
        "",
        "nav liquidity_risk",
    ),
    _t(
        "pod_platform",
        "fund",
        "Multi-manager pod platform",
        "Nền tảng quỹ đa nhóm (pod)",
        "A fund structure that allocates capital to many small independent teams, each with "
        "its own risk limits and drawdown rules.",
        "Cấu trúc quỹ phân bổ vốn cho nhiều nhóm độc lập quy mô nhỏ, mỗi nhóm có giới hạn rủi "
        "ro và quy tắc sụt giảm riêng.",
        "",
        "drawdown aum",
    ),
)

_MACRO = (
    _t(
        "inflation",
        "macro",
        "Inflation",
        "Lạm phát",
        "The rate at which the general price level rises, usually measured by the change in "
        "a consumer price index.",
        "Tốc độ tăng của mặt bằng giá chung, thường đo bằng thay đổi của chỉ số giá tiêu dùng.",
        "π = CPIₜ / CPIₜ₋₁₂ − 1",
        "cpi real_rate",
    ),
    _t(
        "cpi",
        "macro",
        "Consumer price index (CPI)",
        "Chỉ số giá tiêu dùng (CPI)",
        "An index of the cost of a fixed basket of goods and services bought by households.",
        "Chỉ số đo chi phí của một rổ hàng hóa và dịch vụ cố định mà các hộ gia đình mua.",
        "",
        "inflation",
    ),
    _t(
        "gdp",
        "macro",
        "Gross domestic product (GDP)",
        "Tổng sản phẩm trong nước (GDP)",
        "The value of final goods and services produced in a country in a period; real GDP "
        "removes the effect of price changes.",
        "Giá trị hàng hóa và dịch vụ cuối cùng được sản xuất trong một nước trong một kỳ; "
        "GDP thực loại bỏ ảnh hưởng của biến động giá.",
        "",
        "inflation pmi",
    ),
    _t(
        "policy_rate",
        "macro",
        "Policy rate",
        "Lãi suất điều hành",
        "The interest rate set by the central bank to steer short-term borrowing costs.",
        "Lãi suất do ngân hàng trung ương ấn định để định hướng chi phí vay ngắn hạn.",
        "",
        "yield_curve real_rate",
    ),
    _t(
        "yield_curve",
        "macro",
        "Yield curve",
        "Đường cong lợi suất",
        "The yields of bonds of one issuer or credit quality plotted against maturity; its "
        "slope is often used as an economic indicator.",
        "Lợi suất của các trái phiếu cùng một tổ chức phát hành hoặc cùng chất lượng tín dụng "
        "vẽ theo kỳ hạn; độ dốc của nó thường được dùng làm chỉ báo kinh tế.",
        "Độ dốc = y(10 năm) − y(2 năm)",
        "policy_rate",
    ),
    _t(
        "real_rate",
        "macro",
        "Real interest rate",
        "Lãi suất thực",
        "The nominal interest rate adjusted for inflation.",
        "Lãi suất danh nghĩa đã điều chỉnh theo lạm phát.",
        "r_thực ≈ r_danh nghĩa − π",
        "inflation policy_rate",
    ),
    _t(
        "pmi",
        "macro",
        "Purchasing managers' index (PMI)",
        "Chỉ số nhà quản trị mua hàng (PMI)",
        "A survey-based index of business conditions in which values above 50 indicate "
        "expansion of activity and below 50 contraction.",
        "Chỉ số khảo sát điều kiện kinh doanh, trong đó giá trị trên 50 cho thấy hoạt động mở "
        "rộng và dưới 50 cho thấy thu hẹp.",
        "",
        "gdp",
    ),
    _t(
        "exchange_rate",
        "macro",
        "Exchange rate",
        "Tỷ giá",
        "The price of one currency in terms of another, for example VND per US dollar.",
        "Giá của một đồng tiền tính bằng đồng tiền khác, chẳng hạn số đồng Việt Nam đổi được "
        "một đô la Mỹ.",
        "",
        "inflation policy_rate",
    ),
)

_VN = (
    _t(
        "hose",
        "vn-market",
        "HOSE",
        "Sở Giao dịch Chứng khoán TP.HCM (HOSE)",
        "The Ho Chi Minh Stock Exchange. Its stocks trade with a ±7% daily price band, a "
        "100-share board lot and T+2 settlement.",
        "Sở Giao dịch Chứng khoán Thành phố Hồ Chí Minh. Cổ phiếu niêm yết trên HOSE giao "
        "dịch với biên độ giá ±7% mỗi ngày, lô chẵn 100 cổ phiếu và thanh toán T+2.",
        "",
        "hnx upcom price_band board_lot t_plus_2",
    ),
    _t(
        "hnx",
        "vn-market",
        "HNX",
        "Sở Giao dịch Chứng khoán Hà Nội (HNX)",
        "The Hanoi Stock Exchange. Its stocks trade with a ±10% daily band and a 100 VND "
        "tick up to the last HNX share session on 2026-12-23, and on HOSE from 2026-12-28. "
        "The VN30 futures trade on its derivatives market.",
        "Sở Giao dịch Chứng khoán Hà Nội. Cổ phiếu trên HNX giao dịch với biên độ ±10% mỗi "
        "ngày và bước giá 100 đồng đến phiên giao dịch cổ phiếu cuối cùng của HNX ngày "
        "2026-12-23; từ ngày 2026-12-28 chúng giao dịch trên HOSE. Hợp đồng tương lai VN30 "
        "giao dịch trên thị trường phái sinh của sở này.",
        "",
        "hose upcom vn30f price_band",
    ),
    _t(
        "upcom",
        "vn-market",
        "UPCoM",
        "UPCoM",
        "The market for unlisted public companies run by HNX. Its daily band is ±15%, the "
        "tick is 100 VND and only limit orders are available.",
        "Thị trường giao dịch của các công ty đại chúng chưa niêm yết do HNX vận hành. "
        "Biên độ giá ±15% mỗi ngày, bước giá 100 đồng và chỉ có lệnh giới hạn.",
        "",
        "hose hnx price_band",
    ),
    _t(
        "vn30",
        "vn-market",
        "VN30 index",
        "Chỉ số VN30",
        "An index of 30 large, liquid stocks listed on HOSE; the underlying of the VN30 futures.",
        "Chỉ số của 30 cổ phiếu vốn hóa lớn, thanh khoản cao niêm yết trên HOSE; là tài sản cơ "
        "sở của hợp đồng tương lai VN30.",
        "",
        "vn30f hose",
    ),
    _t(
        "price_band",
        "vn-market",
        "Daily price band",
        "Biên độ giá",
        "The maximum daily move allowed from the reference price: ±7% on HOSE, ±10% on HNX, "
        "±15% on UPCoM and ±7% for VN30F. Prices are limited to the band, on the tick grid.",
        "Mức dao động tối đa trong ngày so với giá tham chiếu: ±7% trên HOSE, ±10% trên HNX, "
        "±15% trên UPCoM và ±7% với VN30F. Giá đặt phải nằm trong biên độ và đúng bước giá.",
        "trần = tham chiếu × (1 + biên độ); sàn = tham chiếu × (1 − biên độ)",
        "ceiling_price floor_price reference_price first_day_band",
    ),
    _t(
        "first_day_band",
        "vn-market",
        "First-day price band",
        "Biên độ ngày giao dịch đầu tiên",
        "A wider band for a stock's first listing day and for its first day back after a "
        "suspension of 25 or more trading days on HOSE and HNX, or more than 25 trading days "
        "without a trade on UPCoM (26 or more): ±20% on HOSE, ±30% on HNX, ±40% on UPCoM.",
        "Biên độ rộng hơn cho ngày giao dịch đầu tiên của cổ phiếu và ngày giao dịch trở lại sau "
        "khi bị tạm ngừng từ 25 phiên trở lên trên HOSE và HNX, hoặc sau hơn 25 phiên liên tiếp "
        "không có giao dịch trên UPCoM (từ 26 phiên trở lên): ±20% trên HOSE, ±30% trên HNX, "
        "±40% trên UPCoM.",
        "",
        "price_band",
    ),
    _t(
        "ceiling_price",
        "vn-market",
        "Ceiling price",
        "Giá trần",
        "The highest price an order may carry in a session: the reference price plus the band, "
        "rounded down to the tick grid.",
        "Mức giá cao nhất được phép đặt trong phiên: giá tham chiếu cộng biên độ, làm tròn "
        "xuống theo bước giá.",
        "",
        "floor_price reference_price price_band tick_size",
    ),
    _t(
        "floor_price",
        "vn-market",
        "Floor price",
        "Giá sàn",
        "The lowest price an order may carry in a session: the reference price minus the band, "
        "rounded up to the tick grid.",
        "Mức giá thấp nhất được phép đặt trong phiên: giá tham chiếu trừ biên độ, làm tròn "
        "lên theo bước giá.",
        "",
        "ceiling_price reference_price price_band tick_size",
    ),
    _t(
        "reference_price",
        "vn-market",
        "Reference price",
        "Giá tham chiếu",
        "The price from which the exchange computes the day's ceiling and floor, set from the "
        "previous session by venue rules; for VN30F it is the previous settlement price.",
        "Mức giá làm gốc để sàn tính giá trần và giá sàn trong ngày, được xác định từ phiên "
        "trước theo quy định của từng sàn; với VN30F là giá thanh toán của phiên trước.",
        "",
        "ceiling_price floor_price price_band",
    ),
    _t(
        "tick_size",
        "vn-market",
        "Tick size",
        "Bước giá",
        "The smallest allowed price step. HOSE stocks: 10 VND below 10,000, 50 VND from "
        "10,000 to 49,950 and 100 VND from 50,000; HNX and UPCoM stocks: 100 VND; HOSE "
        "ETFs and covered warrants: 10 VND; VN30F: 0.1 point.",
        "Mức nhảy giá nhỏ nhất được phép. Cổ phiếu HOSE: 10 đồng khi giá dưới 10.000, 50 đồng "
        "từ 10.000 đến 49.950 và 100 đồng từ 50.000; cổ phiếu HNX và UPCoM: 100 đồng; "
        "ETF và chứng quyền trên HOSE: 10 đồng; VN30F: 0,1 điểm.",
        "",
        "price_band ceiling_price",
    ),
    _t(
        "board_lot",
        "vn-market",
        "Board lot",
        "Lô chẵn",
        "The standard trading unit of 100 shares on the regular board. HOSE caps a board-lot "
        "order at 500,000 shares.",
        "Đơn vị giao dịch chuẩn là 100 cổ phiếu trên bảng giao dịch thông thường. HOSE giới hạn "
        "mỗi lệnh lô chẵn tối đa 500.000 cổ phiếu.",
        "",
        "odd_lot hose",
    ),
    _t(
        "odd_lot",
        "vn-market",
        "Odd lot",
        "Lô lẻ",
        "An order of 1 to 99 shares, traded on a separate board from the board lots.",
        "Lệnh có khối lượng từ 1 đến 99 cổ phiếu, được giao dịch trên bảng riêng tách khỏi lô "
        "chẵn.",
        "",
        "board_lot",
    ),
    _t(
        "t_plus_2",
        "vn-market",
        "T+2 settlement",
        "Thanh toán T+2",
        "Stock trades settle on T+2, that is two trading days after the trade date, and shares "
        "bought can be sold only after they settle. Cash short selling is not allowed.",
        "Giao dịch cổ phiếu thanh toán theo T+2, tức sau hai ngày làm việc kể từ ngày giao "
        "dịch, và cổ phiếu mua về chỉ bán được sau khi đã thanh toán. Thị trường cơ sở không cho "
        "bán khống.",
        "",
        "settlement hose",
    ),
    _t(
        "settlement",
        "vn-market",
        "Settlement",
        "Thanh toán bù trừ",
        "The exchange of cash and securities that completes a trade, a set number of trading "
        "days after execution (T+n).",
        "Việc chuyển tiền và chứng khoán để hoàn tất một giao dịch, sau một số ngày làm việc "
        "nhất định kể từ khi khớp lệnh (T+n).",
        "",
        "t_plus_2",
    ),
    _t(
        "ato_atc",
        "vn-market",
        "ATO and ATC orders",
        "Lệnh ATO và ATC",
        "ATO is an at-the-open order matched in the opening auction (09:00-09:15 on HOSE); "
        "ATC is an at-the-close order matched in the closing auction (14:30-14:45).",
        "ATO là lệnh xác định giá mở cửa, khớp trong phiên khớp lệnh định kỳ mở cửa "
        "(09:00-09:15 trên HOSE); ATC là lệnh xác định giá đóng cửa, khớp trong phiên khớp "
        "lệnh định kỳ đóng cửa (14:30-14:45).",
        "",
        "continuous_session auction",
    ),
    _t(
        "continuous_session",
        "vn-market",
        "Continuous matching session",
        "Phiên khớp lệnh liên tục",
        "The part of the day in which orders are matched on arrival. On HOSE it runs "
        "09:15-11:30 and 13:00-14:30; on HNX 09:00-11:30 and 13:00-14:30; on UPCoM "
        "09:00-11:30 and 13:00-15:00.",
        "Phần thời gian trong ngày mà lệnh được khớp ngay khi vào sổ. Trên HOSE là 09:15-11:30 "
        "và 13:00-14:30; trên HNX là 09:00-11:30 và 13:00-14:30; trên UPCoM là 09:00-11:30 "
        "và 13:00-15:00.",
        "",
        "ato_atc auction",
    ),
    _t(
        "plo",
        "vn-market",
        "Post-close order (PLO)",
        "Lệnh giao dịch sau giờ (PLO)",
        "A limit order matched at the closing price in the 14:45-15:00 session on HNX.",
        "Lệnh giới hạn khớp theo giá đóng cửa trong phiên 14:45-15:00 trên HNX.",
        "",
        "hnx ato_atc",
    ),
    _t(
        "foreign_flow",
        "vn-market",
        "Foreign investor flow",
        "Giao dịch khối ngoại",
        "The buying and selling of foreign investors; net foreign flow is foreign buy value "
        "minus foreign sell value and is a descriptive statistic, not a forecast.",
        "Hoạt động mua và bán của nhà đầu tư nước ngoài; giá trị mua bán ròng của khối ngoại là "
        "giá trị mua trừ giá trị bán và chỉ là thống kê mô tả, không phải dự báo.",
        "Ròng = giá trị mua − giá trị bán",
        "foreign_room",
    ),
    _t(
        "foreign_room",
        "vn-market",
        "Foreign ownership room",
        "Room ngoại",
        "The number of shares foreign investors may still hold under the foreign ownership "
        "limit (FOL), which differs per company and sector. When the room is used up, foreign "
        "buy orders are rejected.",
        "Số cổ phiếu mà nhà đầu tư nước ngoài còn được phép nắm giữ theo tỷ lệ sở hữu nước ngoài "
        "tối đa, tỷ lệ này khác nhau theo công ty và ngành. Khi hết room, lệnh mua của khối "
        "ngoại bị từ chối.",
        "room = giới hạn × cổ phiếu lưu hành − cổ phiếu khối ngoại đang nắm",
        "foreign_flow",
    ),
    _t(
        "negotiated_trade",
        "vn-market",
        "Negotiated trade",
        "Giao dịch thỏa thuận",
        "A put-through trade agreed by two parties, priced inside the day's band. The minimum "
        "size is 20,000 shares on HOSE and 5,000 on HNX; it does not set the closing price.",
        "Giao dịch hai bên tự thỏa thuận rồi báo sàn, giá nằm trong biên độ của ngày. Khối "
        "lượng tối thiểu là 20.000 cổ phiếu trên HOSE và 5.000 trên HNX; giao dịch này không "
        "xác lập giá đóng cửa.",
        "",
        "board_lot price_band",
    ),
    _t(
        "restricted_stock",
        "vn-market",
        "Restricted stock",
        "Cổ phiếu hạn chế giao dịch",
        "A stock flagged as trading-restricted on HOSE. It trades in whole lots by periodic "
        "call auctions of 15 minutes instead of continuous matching.",
        "Cổ phiếu bị gắn cảnh báo hạn chế giao dịch trên HOSE. Cổ phiếu này chỉ giao dịch lô "
        "chẵn theo các phiên khớp lệnh định kỳ 15 phút thay vì khớp lệnh liên tục.",
        "",
        "auction hose",
    ),
    _t(
        "covered_warrant",
        "vn-market",
        "Covered warrant (CW)",
        "Chứng quyền có bảo đảm (CW)",
        "A call warrant on a share issued by a securities company and listed on HOSE, "
        "cash-settled at expiry on the mean of the underlying's last five closes. Its tick "
        "is 10 VND and its daily limit moves with the underlying's limits divided by the "
        "conversion ratio.",
        "Chứng quyền mua trên một cổ phiếu do công ty chứng khoán phát hành và niêm yết trên "
        "HOSE, thanh toán bằng tiền khi đáo hạn theo trung bình giá đóng cửa năm phiên cuối của "
        "cổ phiếu cơ sở. Bước giá là 10 đồng và mức giá giới hạn trong ngày thay đổi theo giới "
        "hạn của cổ phiếu cơ sở chia cho tỷ lệ chuyển đổi.",
        "C_cw = BS(S, K, T, r, σ, q) / N",
        "call_option black_scholes hose",
    ),
    _t(
        "vn30f",
        "vn-market",
        "VN30 futures (VN30F)",
        "Hợp đồng tương lai VN30 (VN30F)",
        "Cash-settled futures on the VN30 index on the HNX derivatives market: 100,000 VND "
        "per index point, a 0.1-point tick, a ±7% daily band, an initial margin of 17% and "
        "daily mark to market. Expiry is the third Thursday of the contract month.",
        "Hợp đồng tương lai thanh toán bằng tiền trên chỉ số VN30 trên thị trường phái sinh của "
        "HNX: 100.000 đồng mỗi điểm chỉ số, bước giá 0,1 điểm, biên độ ±7% mỗi ngày, ký quỹ ban "
        "đầu 17% và tính lại lãi lỗ theo giá thị trường hằng ngày. Ngày đáo hạn là thứ Năm "
        "thứ ba của tháng hợp đồng.",
        "Giá trị hợp đồng = chỉ số × 100.000",
        "futures basis mark_to_market vn30",
    ),
    _t(
        "sale_tax",
        "vn-market",
        "Securities sale tax",
        "Thuế bán chứng khoán",
        "A personal income tax of 0.1% of the sale value of securities, charged on sales "
        "only; VietQuant models it as 10 basis points on the sell side.",
        "Thuế thu nhập cá nhân 0,1% trên giá trị chứng khoán bán ra, chỉ tính khi bán; "
        "VietQuant mô hình hóa là 10 điểm cơ bản ở chiều bán.",
        "thuế = 0,1% × giá trị bán",
        "transaction_cost",
    ),
    _t(
        "ex_rights_date",
        "vn-market",
        "Ex-rights date",
        "Ngày giao dịch không hưởng quyền",
        "The first trading day on which buyers no longer receive an announced dividend or "
        "right; the reference price is adjusted for it.",
        "Ngày giao dịch đầu tiên mà người mua không còn được hưởng cổ tức hay quyền đã công bố; "
        "giá tham chiếu được điều chỉnh tương ứng.",
        "",
        "dividend reference_price",
    ),
    _t(
        "vn_holidays",
        "vn-market",
        "Exchange holidays",
        "Ngày nghỉ giao dịch",
        "Weekdays on which the Vietnamese exchanges are closed, including the Tet break, the "
        "Hung Kings day, 30 April, 1 May and National Day.",
        "Các ngày trong tuần mà sàn giao dịch Việt Nam đóng cửa, gồm kỳ nghỉ Tết Nguyên đán, "
        "giỗ Tổ Hùng Vương, 30/4, 1/5 và Quốc khánh.",
        "",
        "settlement",
    ),
    _t(
        "vn_index",
        "vn-market",
        "VN-Index",
        "VN-Index",
        "The capitalisation-weighted index of the stocks listed on HOSE, the usual gauge of "
        "the Vietnamese equity market.",
        "Chỉ số tính theo vốn hóa của các cổ phiếu niêm yết trên HOSE, thước đo thường dùng "
        "cho thị trường chứng khoán Việt Nam.",
        "",
        "hose vn30",
    ),
    _t(
        "margin_lending",
        "vn-market",
        "Margin lending",
        "Cho vay ký quỹ (margin)",
        "A broker loan against securities that lets an investor hold more stock than cash "
        "allows; it has an interest cost and a forced-sale risk when collateral value falls.",
        "Khoản vay của công ty chứng khoán có tài sản đảm bảo là chứng khoán, cho phép nhà đầu "
        "tư nắm giữ nhiều cổ phiếu hơn số tiền có; có chi phí lãi vay và rủi ro bị bán giải "
        "chấp khi giá trị tài sản đảm bảo giảm.",
        "",
        "leverage margin_requirement",
    ),
)

TERMS: tuple[Term, ...] = (
    *_RETURNS,
    *_PERFORMANCE,
    *_RISK,
    *_MICROSTRUCTURE,
    *_DERIVATIVES,
    *_PORTFOLIO,
    *_STATISTICS,
    *_RESEARCH,
    *_FUND,
    *_MACRO,
    *_VN,
)

_BY_KEY = {t.key: t for t in TERMS}


def term(key: str) -> Term:
    """The entry with ``key``; raises :class:`TrainingDataError` for an unknown key."""
    try:
        return _BY_KEY[key]
    except KeyError:
        raise TrainingDataError(f"unknown glossary key {key!r}") from None


def _render(entry: Term, lang: str) -> str:
    own, other = (entry.vi, entry.en) if lang == "vi" else (entry.en, entry.vi)
    definition = entry.vi_def if lang == "vi" else entry.en_def
    lines = [f"{own} ({other})", definition]
    if entry.formula:
        lines.append(("Công thức: " if lang == "vi" else "Formula: ") + entry.formula)
    if entry.related:
        names = [(_BY_KEY[k].vi if lang == "vi" else _BY_KEY[k].en) for k in entry.related]
        lines.append(("Xem thêm: " if lang == "vi" else "See also: ") + "; ".join(names))
    return "\n".join(lines)


def glossary_documents(langs: tuple[str, ...] | list[str] = ("vi", "en")) -> list[Document]:
    """One :class:`Document` per term and language, in glossary order (``kind="glossary"``)."""
    wanted = require_langs(langs)
    docs = []
    for entry in TERMS:
        for lang in wanted:
            docs.append(
                Document(
                    id=content_id("doc", "glossary", entry.key, lang),
                    text=_render(entry, lang),
                    lang=lang,
                    kind="glossary",
                    source=f"vietquant.training.glossary:{entry.key}",
                    license="Apache-2.0",
                    meta={"key": entry.key, "category": entry.category, "synthetic": False},
                )
            )
    return docs
