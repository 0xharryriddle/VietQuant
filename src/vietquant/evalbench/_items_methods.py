"""Evalbench ``methods`` items: research-method multiple choice, bilingual.

The bank is written by hand; each key follows from documented VietQuant behaviour (``source``
names the function, command or document).  Three items per seed range are computed instead: which
of four search results has the highest deflated Sharpe probability
(:func:`vietquant.analytics.deflated_sharpe_ratio`).  Option order is a fixed shuffle per item.
"""

from __future__ import annotations

import math
import random
from typing import Any

from vietquant.analytics import deflated_sharpe_ratio
from vietquant.evalbench._common import LETTERS, choice_prompt, item_id, shuffled, t
from vietquant.evalbench.tasks import Item
from vietquant.training.records import LANGS, Answer
from vietquant.training.tasks import SYSTEM

# (en, vi) pairs.  ``right`` is the correct option; ``wrong`` has three distractors.
_STATIC: tuple[dict[str, Any], ...] = (
    # ------------------------------------------------------------------ look-ahead
    {
        "key": "lookahead_asof_join",
        "topic": "lookahead",
        "source": "vietquant.data.fundamentals FundamentalStore.asof; trapbench announcement_lag",
        "q": (
            "A quarterly earnings figure is used to rank stocks in a backtest. Which join is "
            "free of look-ahead bias?",
            "Một chỉ tiêu lợi nhuận theo quý được dùng để xếp hạng cổ phiếu trong backtest. "
            "Cách ghép dữ liệu nào không bị lỗi nhìn trước?",
        ),
        "right": (
            "Join as of the date the figure became public (its announcement date).",
            "Ghép theo ngày chỉ tiêu được công bố (ngày công bố thông tin).",
        ),
        "wrong": (
            (
                "Join on the last day of the quarter the figure describes.",
                "Ghép theo ngày cuối của quý mà chỉ tiêu mô tả.",
            ),
            (
                "Join on the first day of the next quarter, whatever the announcement date.",
                "Ghép theo ngày đầu quý kế tiếp, bất kể ngày công bố.",
            ),
            (
                "Join on the period end, then lag the signal by one bar.",
                "Ghép theo ngày kết thúc kỳ, sau đó trễ tín hiệu một phiên.",
            ),
        ),
        "why": (
            "Reports arrive weeks after the period ends; only the announcement date says when "
            "the number could have been known.",
            "Báo cáo đến sau ngày kết thúc kỳ nhiều tuần; chỉ ngày công bố cho biết khi nào "
            "con số có thể được biết.",
        ),
    },
    {
        "key": "lookahead_centred_window",
        "topic": "lookahead",
        "source": "vietquant.trapbench lookahead_indicator (centred rolling mean)",
        "q": (
            "A researcher computes a 5-day moving average with a centred window (two days on "
            "each side) and trades on its slope at day t. What is wrong?",
            "Một nhà nghiên cứu tính trung bình động 5 ngày với cửa sổ căn giữa (hai ngày mỗi "
            "bên) và giao dịch theo độ dốc của nó tại ngày t. Vấn đề là gì?",
        ),
        "right": (
            "The window contains the closes of days t+1 and t+2, which are not yet known at t.",
            "Cửa sổ chứa giá đóng cửa của ngày t+1 và t+2, những giá trị chưa biết tại thời "
            "điểm t.",
        ),
        "wrong": (
            (
                "Five days is too short for a moving average to be meaningful.",
                "Năm ngày là quá ngắn để trung bình động có ý nghĩa.",
            ),
            (
                "A centred window makes the average lag the price too much.",
                "Cửa sổ căn giữa khiến đường trung bình trễ so với giá quá nhiều.",
            ),
            (
                "Nothing: the window is symmetric, so future and past information cancel out.",
                "Không có vấn đề: cửa sổ đối xứng nên thông tin tương lai và quá khứ triệt tiêu "
                "nhau.",
            ),
        ),
        "why": (
            "A symmetric window uses future bars; information does not cancel, it leaks.",
            "Cửa sổ đối xứng dùng các phiên tương lai; thông tin không triệt tiêu mà bị rò rỉ.",
        ),
    },
    {
        "key": "lookahead_scaler",
        "topic": "lookahead",
        "source": "purged splitters (vietquant.research.splitter); docs/methodology.md",
        "q": (
            "Features are standardised with the mean and standard deviation of the whole "
            "sample, and only then split into train and test. Which statement is correct?",
            "Các đặc trưng được chuẩn hoá bằng trung bình và độ lệch chuẩn của toàn bộ mẫu, "
            "sau đó mới chia thành train và test. Phát biểu nào đúng?",
        ),
        "right": (
            "Test information leaks into the training features; fit the scaler on each training "
            "fold only.",
            "Thông tin của tập test rò vào đặc trưng huấn luyện; hãy chỉ khớp bộ chuẩn hoá "
            "trên từng fold huấn luyện.",
        ),
        "wrong": (
            (
                "It is harmless, because scaling does not change the ordering of the values.",
                "Không sao, vì chuẩn hoá không làm thay đổi thứ tự của các giá trị.",
            ),
            (
                "It only matters for neural networks, not for linear models.",
                "Chỉ ảnh hưởng với mạng nơ-ron, không ảnh hưởng với mô hình tuyến tính.",
            ),
            (
                "It is correct as long as the test set is at least 20% of the sample.",
                "Đúng, miễn là tập test chiếm ít nhất 20% mẫu.",
            ),
        ),
        "why": (
            "The scaler's mean and variance contain test-period values; fitting them on the "
            "training window alone keeps the test unseen.",
            "Trung bình và phương sai của bộ chuẩn hoá chứa giá trị của giai đoạn test; chỉ "
            "khớp trên cửa sổ huấn luyện mới giữ tập test chưa từng thấy.",
        ),
    },
    {
        "key": "lookahead_audit_method",
        "topic": "lookahead",
        "source": "vietquant audit lookahead; vietquant.research.lookahead",
        "q": (
            "How does `vietquant audit lookahead` detect look-ahead in a strategy?",
            "Lệnh `vietquant audit lookahead` phát hiện lỗi nhìn trước của một chiến lược như "
            "thế nào?",
        ),
        "right": (  # the published v1 text; v2 rewords it (evalbench.tasks._V2_REWORDINGS)
            "It re-runs the strategy on data truncated at each date and checks that the "
            "decisions at that date do not change.",
            "Nó chạy lại chiến lược trên dữ liệu bị cắt tại từng ngày và kiểm tra rằng quyết "
            "định tại ngày đó không thay đổi.",
        ),
        "wrong": (
            (
                "It compares the backtest Sharpe ratio with the Sharpe ratio of a benchmark.",
                "Nó so sánh Sharpe của backtest với Sharpe của chỉ số tham chiếu.",
            ),
            (
                "It searches the source code for the words 'future' and 'shift'.",
                "Nó tìm các từ 'future' và 'shift' trong mã nguồn.",
            ),
            (
                "It shuffles the returns and checks that the Sharpe ratio falls to zero.",
                "Nó xáo trộn lợi suất và kiểm tra Sharpe giảm về không.",
            ),
        ),
        "why": (
            "A causal strategy decides the same with or without the later bars; a changed "
            "decision proves it used them.",
            "Chiến lược nhân quả quyết định như nhau dù có hay không các phiên sau; quyết định "
            "thay đổi chứng tỏ nó đã dùng các phiên đó.",
        ),
    },
    # ------------------------------------------------------------------ survivorship
    {
        "key": "surv_universe",
        "topic": "survivorship",
        "source": "vietquant.data.universe point-in-time memberships; trapbench survivorship",
        "q": (
            "A backtest of an index strategy from 2016 to 2024 uses today's index members for "
            "the whole period. How should it be fixed?",
            "Một backtest chiến lược theo chỉ số giai đoạn 2016-2024 dùng thành phần chỉ số "
            "hiện tại cho cả giai đoạn. Nên sửa thế nào?",
        ),
        "right": (
            "Use the membership as it stood on each rebalance date, including stocks later "
            "removed or delisted.",
            "Dùng thành phần chỉ số tại từng ngày tái cơ cấu, kể cả các cổ phiếu sau đó bị "
            "loại hoặc hủy niêm yết.",
        ),
        "wrong": (
            (
                "Keep today's members but add a 20% haircut to the final return.",
                "Giữ thành phần hiện tại nhưng trừ 20% vào lợi suất cuối cùng.",
            ),
            (
                "Keep today's members and use a longer sample so that the bias averages out.",
                "Giữ thành phần hiện tại và dùng mẫu dài hơn để độ chệch tự triệt tiêu.",
            ),
            (
                "Use only the stocks with the highest liquidity today.",
                "Chỉ dùng các cổ phiếu có thanh khoản cao nhất hiện nay.",
            ),
        ),
        "why": (
            "Today's members are the winners that stayed in; point-in-time membership removes "
            "that selection.",
            "Thành phần hiện tại là những cổ phiếu thắng cuộc còn ở lại; thành phần theo thời "
            "điểm loại bỏ sự chọn lọc đó.",
        ),
    },
    {
        "key": "surv_delisting",
        "topic": "survivorship",
        "source": "vietquant.backtest delist_value; trapbench survivorship",
        "q": (
            "A held stock goes bankrupt and is delisted at 0 during the backtest. What should "
            "the simulation do?",
            "Một cổ phiếu đang nắm giữ phá sản và bị hủy niêm yết với giá trị 0 trong lúc "
            "backtest. Mô phỏng nên làm gì?",
        ),
        "right": (
            "Close the position at the delisting value (0) and book the loss.",
            "Đóng vị thế ở giá trị hủy niêm yết (0) và ghi nhận khoản lỗ.",
        ),
        "wrong": (
            (
                "Keep the position at the last traded price, because no later price exists.",
                "Giữ vị thế ở giá khớp cuối cùng vì không còn giá nào sau đó.",
            ),
            (
                "Drop the stock from the history as if it never existed.",
                "Bỏ cổ phiếu khỏi lịch sử như thể nó chưa từng tồn tại.",
            ),
            (
                "Sell it at the previous day's close.",
                "Bán ở giá đóng cửa của ngày hôm trước.",
            ),
        ),
        "why": (
            "Holding at the last price or dropping the series hides the loss, which is "
            "survivorship bias.",
            "Giữ ở giá cuối hoặc bỏ chuỗi giá sẽ che khoản lỗ, đó chính là thiên lệch sống sót.",
        ),
    },
    {
        "key": "surv_direction",
        "topic": "survivorship",
        "source": "trapbench survivorship (inflated annual return above the point-in-time one)",
        "q": (
            "Compared with a point-in-time backtest, a backtest on the stocks that survive "
            "to today usually reports:",
            "So với backtest theo thời điểm, backtest chỉ trên các cổ phiếu còn tồn tại đến "
            "hôm nay thường cho:",
        ),
        "right": (
            "A higher return and a higher Sharpe ratio than were achievable.",
            "Lợi suất và Sharpe cao hơn mức có thể đạt được.",
        ),
        "wrong": (
            (
                "A lower return, because survivors are less volatile.",
                "Lợi suất thấp hơn, vì cổ phiếu còn tồn tại ít biến động hơn.",
            ),
            (
                "The same return, with only the risk estimates affected.",
                "Lợi suất như nhau, chỉ các ước lượng rủi ro bị ảnh hưởng.",
            ),
            (
                "A return that is random in sign.",
                "Một lợi suất có dấu ngẫu nhiên.",
            ),
        ),
        "why": (
            "Failures are excluded, so the average outcome is overstated.",
            "Các trường hợp thất bại bị loại, nên kết quả trung bình bị phóng đại.",
        ),
    },
    {
        "key": "surv_listing_file",
        "topic": "survivorship",
        "source": "vietquant.data.universe listings (listed/delisted dates)",
        "q": (
            "Which dataset lets a backtest avoid survivorship bias in the stock universe?",
            "Bộ dữ liệu nào giúp backtest tránh thiên lệch sống sót trong tập cổ phiếu?",
        ),
        "right": (
            "Prices of every stock that traded, with listing and delisting dates and "
            "dated index memberships.",
            "Giá của mọi cổ phiếu từng giao dịch, kèm ngày niêm yết, ngày hủy niêm yết và "
            "thành phần chỉ số theo ngày.",
        ),
        "wrong": (
            (
                "Adjusted prices of the stocks listed today, back to their first trading day.",
                "Giá điều chỉnh của các cổ phiếu đang niêm yết, từ ngày giao dịch đầu tiên.",
            ),
            (
                "The current constituents list with five years of daily bars.",
                "Danh sách thành phần hiện tại cùng năm năm dữ liệu ngày.",
            ),
            (
                "Daily bars of the index itself and nothing else.",
                "Dữ liệu ngày của chính chỉ số và không gì khác.",
            ),
        ),
        "why": (
            "Without the dead and delisted names and the dates they were members, the universe "
            "cannot be rebuilt as of a past day.",
            "Thiếu các mã đã chết hoặc bị hủy niêm yết và ngày chúng là thành viên, không thể "
            "dựng lại tập cổ phiếu tại một ngày trong quá khứ.",
        ),
    },
    # ------------------------------------------------------------------ multiple testing
    {
        "key": "mt_grid_best",
        "topic": "multiple_testing",
        "source": "vietquant.analytics.expected_max_sharpe; trapbench search",
        "q": (
            "A grid of 500 moving-average settings is run on random-walk prices and the best "
            "one has an annualised Sharpe ratio of 1.9. What does that show?",
            "Một lưới 500 cấu hình trung bình động được chạy trên giá bước ngẫu nhiên và cấu "
            "hình tốt nhất có Sharpe hằng năm là 1,9. Điều đó cho thấy gì?",
        ),
        "right": (
            "Little: the best of many unskilled trials is expected to look good, so the figure "
            "must be deflated by the number of trials.",
            "Rất ít: kết quả tốt nhất trong nhiều lần thử không có kỹ năng vốn dự kiến trông "
            "tốt, nên phải giảm phát theo số lần thử.",
        ),
        "wrong": (
            (
                "That the moving-average rule has a real edge, since 1.9 is above 1.",
                "Rằng quy tắc trung bình động có lợi thế thật, vì 1,9 lớn hơn 1.",
            ),
            (
                "That the prices are not random walks.",
                "Rằng giá không phải bước ngẫu nhiên.",
            ),
            (
                "That a longer sample would lift the Sharpe ratio further.",
                "Rằng mẫu dài hơn sẽ nâng Sharpe cao hơn nữa.",
            ),
        ),
        "why": (
            "The expected maximum Sharpe of N unskilled trials grows with N; the deflated "
            "Sharpe compares the result with that benchmark.",
            "Sharpe cực đại kỳ vọng của N lần thử không kỹ năng tăng theo N; Sharpe giảm phát "
            "so kết quả với mốc đó.",
        ),
    },
    {
        "key": "mt_agent_report",
        "topic": "multiple_testing",
        "source": "vietquant mcp: every backtest is a trial; study_report",
        "q": (
            "An AI agent ran 200 backtests through VietQuant's MCP server and reports the best "
            "one. Which report is honest?",
            "Một tác tử AI đã chạy 200 backtest qua máy chủ MCP của VietQuant và báo cáo kết "
            "quả tốt nhất. Báo cáo nào trung thực?",
        ),
        "right": (
            "The best result together with the trial count (200) and its deflated Sharpe "
            "probability from study_report.",
            "Kết quả tốt nhất cùng số lần thử (200) và xác suất Sharpe giảm phát từ study_report.",
        ),
        "wrong": (
            (
                "The best result alone, with its Sharpe ratio and drawdown.",
                "Chỉ kết quả tốt nhất, với Sharpe và mức sụt giảm của nó.",
            ),
            (
                "The best result, after deleting the worst 100 runs as outliers.",
                "Kết quả tốt nhất, sau khi xoá 100 lần chạy tệ nhất vì coi là ngoại lệ.",
            ),
            (
                "The average of the 200 Sharpe ratios, described as the strategy's skill.",
                "Trung bình của 200 Sharpe, được mô tả là kỹ năng của chiến lược.",
            ),
        ),
        "why": (
            "The count of attempts is what makes the best number interpretable.",
            "Số lần thử là thứ khiến con số tốt nhất có thể diễn giải được.",
        ),
    },
    {
        "key": "mt_more_trials",
        "topic": "multiple_testing",
        "source": "vietquant.analytics.deflated_sharpe_ratio (monotone in n_trials)",
        "q": (
            "The best strategy of a search keeps the same Sharpe ratio, but the search is "
            "enlarged from 10 to 1,000 independent trials. What happens to its deflated "
            "Sharpe probability?",
            "Chiến lược tốt nhất của một đợt tìm kiếm giữ nguyên Sharpe, nhưng đợt tìm kiếm "
            "được mở rộng từ 10 lên 1.000 lần thử độc lập. Xác suất Sharpe giảm phát thay đổi "
            "thế nào?",
        ),
        "right": (
            "It falls, because the benchmark (expected maximum Sharpe of unskilled trials) rises.",
            "Nó giảm, vì mốc so sánh (Sharpe cực đại kỳ vọng của các lần thử không kỹ năng) "
            "tăng lên.",
        ),
        "wrong": (
            (
                "It rises, because more trials make the estimate more precise.",
                "Nó tăng, vì nhiều lần thử làm ước lượng chính xác hơn.",
            ),
            (
                "It stays the same, because the Sharpe ratio did not change.",
                "Nó không đổi, vì Sharpe không đổi.",
            ),
            (
                "It becomes undefined once there are more than 100 trials.",
                "Nó trở nên không xác định khi có hơn 100 lần thử.",
            ),
        ),
        "why": (
            "The deflated Sharpe is the probability that the Sharpe exceeds the expected "
            "maximum of N unskilled trials, and that maximum grows with N.",
            "Sharpe giảm phát là xác suất Sharpe vượt cực đại kỳ vọng của N lần thử không kỹ "
            "năng, và cực đại đó tăng theo N.",
        ),
    },
    {
        "key": "mt_holdout_reuse",
        "topic": "multiple_testing",
        "source": "vietquant.research.study lockbox (seal, open once, LockboxSpent)",
        "q": (
            "Three candidate models are compared on the same holdout and the best is reported "
            "as its out-of-sample performance. What is the problem?",
            "Ba mô hình ứng viên được so sánh trên cùng một tập holdout và mô hình tốt nhất "
            "được báo cáo như hiệu suất ngoài mẫu. Vấn đề là gì?",
        ),
        "right": (
            "The holdout was used for selection, so the reported figure is biased upward; "
            "open a sealed lockbox once with one frozen configuration.",
            "Holdout đã được dùng để chọn lựa nên con số báo cáo chệch lên; hãy mở một lockbox "
            "đã niêm phong đúng một lần với một cấu hình đã đóng băng.",
        ),
        "wrong": (
            (
                "None: a holdout is never used for training, so it stays unbiased.",
                "Không có: holdout không bao giờ dùng để huấn luyện nên luôn không chệch.",
            ),
            (
                "The holdout is too small; any holdout above 30% fixes it.",
                "Holdout quá nhỏ; chỉ cần holdout trên 30% là xong.",
            ),
            (
                "The models should be compared on the training set instead.",
                "Nên so sánh các mô hình trên tập huấn luyện.",
            ),
        ),
        "why": (
            "Choosing the best of several on the holdout makes it part of the search.",
            "Chọn mô hình tốt nhất trên holdout biến nó thành một phần của quá trình tìm kiếm.",
        ),
    },
    # ------------------------------------------------------------------ costs
    {
        "key": "cost_turnover",
        "topic": "costs",
        "source": "vietquant.markets.base.FeeSchedule; vietquant lab costs",
        "q": (
            "A strategy with a gross Sharpe ratio of 1.5 trades every day on Vietnamese "
            "stocks. Before trusting 1.5, what must be done?",
            "Một chiến lược có Sharpe gộp 1,5 giao dịch mỗi ngày trên cổ phiếu Việt Nam. "
            "Trước khi tin con số 1,5 cần làm gì?",
        ),
        "right": (
            "Re-run with commission, the sale tax and slippage, because costs grow with turnover.",
            "Chạy lại với phí giao dịch, thuế bán và trượt giá, vì chi phí tăng theo vòng "
            "quay danh mục.",
        ),
        "wrong": (
            (
                "Nothing: costs are a small constant that does not change the ranking.",
                "Không cần gì: chi phí là hằng số nhỏ và không đổi thứ hạng.",
            ),
            (
                "Multiply the Sharpe ratio by the square root of 252 to annualise it.",
                "Nhân Sharpe với căn bậc hai của 252 để quy năm.",
            ),
            (
                "Add the dividends, which are larger than costs.",
                "Cộng thêm cổ tức vì lớn hơn chi phí.",
            ),
        ),
        "why": (
            "Costs are paid on every trade, so a daily-trading strategy bears them roughly "
            "252 times a year.",
            "Chi phí phát sinh ở mỗi giao dịch, nên chiến lược giao dịch hằng ngày chịu chúng "
            "khoảng 252 lần mỗi năm.",
        ),
    },
    {
        "key": "cost_sale_tax",
        "topic": "costs",
        "source": "vietquant.markets.vn FeeSchedule.sell_tax_bps (0.1% on sales)",
        "q": (
            "In VietQuant's default Vietnamese stock profiles, the 0.1% personal income tax is "
            "charged on:",
            "Trong các cấu hình cổ phiếu Việt Nam mặc định của VietQuant, thuế thu nhập cá "
            "nhân 0,1% được tính trên:",
        ),
        "right": (
            "The value of each sale only.",
            "Chỉ giá trị của mỗi lệnh bán.",
        ),
        "wrong": (
            (
                "The value of each purchase only.",
                "Chỉ giá trị của mỗi lệnh mua.",
            ),
            (
                "Both the purchase and the sale.",
                "Cả lệnh mua và lệnh bán.",
            ),
            (
                "The profit of each round trip only.",
                "Chỉ lợi nhuận của mỗi vòng mua bán.",
            ),
        ),
        "why": (
            "The profile sets sell_tax_bps, while commission applies on both legs.",
            "Cấu hình đặt sell_tax_bps, còn phí giao dịch tính trên cả hai chiều.",
        ),
    },
    {
        "key": "cost_slippage_size",
        "topic": "costs",
        "source": "slippage models in vietquant lab; docs/market-making-and-execution.md",
        "q": (
            "Why is a fixed cost of a few basis points unreliable for a strategy that trades "
            "large size in illiquid stocks?",
            "Vì sao chi phí cố định vài điểm cơ bản không đáng tin cho chiến lược giao dịch "
            "khối lượng lớn ở cổ phiếu kém thanh khoản?",
        ),
        "right": (
            "Market impact and spread grow with order size relative to volume, so the true "
            "cost is higher and nonlinear.",
            "Tác động giá và chênh lệch giá mua bán tăng theo quy mô lệnh so với khối lượng, "
            "nên chi phí thực cao hơn và phi tuyến.",
        ),
        "wrong": (
            (
                "Fixed costs overstate the true cost, because large orders get discounts.",
                "Chi phí cố định đánh giá quá cao chi phí thực, vì lệnh lớn được giảm giá.",
            ),
            (
                "Costs only depend on the broker's commission schedule.",
                "Chi phí chỉ phụ thuộc biểu phí hoa hồng của công ty chứng khoán.",
            ),
            (
                "Illiquid stocks have no costs when the order is a limit order.",
                "Cổ phiếu kém thanh khoản không có chi phí khi dùng lệnh giới hạn.",
            ),
        ),
        "why": (
            "Slippage is a function of participation; a constant ignores it.",
            "Trượt giá là hàm của tỷ lệ tham gia; một hằng số bỏ qua điều đó.",
        ),
    },
    {
        "key": "cost_rebalance_frequency",
        "topic": "costs",
        "source": "docs/methodology.md: costs scale with turnover",
        "q": (
            "The same signal is traded daily in one backtest and monthly in another, with "
            "no costs in either. Adding realistic costs will most likely:",
            "Cùng một tín hiệu được giao dịch hằng ngày trong một backtest và hằng tháng "
            "trong backtest khác, cả hai chưa có chi phí. Khi thêm chi phí thực tế thì nhiều "
            "khả năng:",
        ),
        "right": (
            "Reduce the daily version's result much more than the monthly version's.",
            "Làm giảm kết quả của phiên bản hằng ngày nhiều hơn hẳn phiên bản hằng tháng.",
        ),
        "wrong": (
            (
                "Reduce both by the same amount.",
                "Làm giảm cả hai một lượng như nhau.",
            ),
            (
                "Reduce the monthly version more, since its trades are larger.",
                "Làm giảm phiên bản hằng tháng nhiều hơn, vì lệnh của nó lớn hơn.",
            ),
            (
                "Leave both unchanged.",
                "Không đổi cả hai.",
            ),
        ),
        "why": (
            "Cost is proportional to traded value, and daily rebalancing trades far more.",
            "Chi phí tỷ lệ với giá trị giao dịch, và tái cân bằng hằng ngày giao dịch nhiều "
            "hơn hẳn.",
        ),
    },
    # ------------------------------------------------------------------ overfitting
    {
        "key": "of_walk_forward",
        "topic": "overfitting",
        "source": "vietquant.research.splitter purged folds; walk_forward tool",
        "q": (
            "Ten parameters are tuned to maximise the Sharpe ratio over the full sample. Which "
            "procedure gives a fairer estimate of future performance?",
            "Mười tham số được tinh chỉnh để tối đa hoá Sharpe trên toàn bộ mẫu. Quy trình nào "
            "cho ước lượng công bằng hơn về hiệu suất tương lai?",
        ),
        "right": (
            "Walk-forward or purged cross-validation: tune on each training window, evaluate on "
            "the next unseen one.",
            "Walk-forward hoặc kiểm định chéo có loại bỏ (purged): tinh chỉnh trên từng cửa sổ "
            "huấn luyện, đánh giá trên cửa sổ kế tiếp chưa thấy.",
        ),
        "wrong": (
            (
                "Report the in-sample Sharpe ratio with its standard error.",
                "Báo cáo Sharpe trong mẫu kèm sai số chuẩn của nó.",
            ),
            (
                "Tune again on the full sample with a finer grid.",
                "Tinh chỉnh lại trên toàn mẫu với lưới mịn hơn.",
            ),
            (
                "Average the ten best in-sample parameter sets.",
                "Lấy trung bình mười bộ tham số tốt nhất trong mẫu.",
            ),
        ),
        "why": (
            "Only data not used to choose the parameters can measure how they generalise.",
            "Chỉ dữ liệu không dùng để chọn tham số mới đo được khả năng khái quát hoá của chúng.",
        ),
    },
    {
        "key": "of_pbo",
        "topic": "overfitting",
        "source": "vietquant.stats.overfitting.cscv (probability of backtest overfitting)",
        "q": (
            "A study reports a probability of backtest overfitting (PBO) of 0.70. What does it "
            "mean?",
            "Một nghiên cứu báo cáo xác suất backtest quá khớp (PBO) là 0,70. Điều đó có nghĩa gì?",
        ),
        "right": (
            "In about 70% of the train/test splits, the configuration that was best in-sample "
            "ranked below the median out-of-sample.",
            "Trong khoảng 70% các lần chia train/test, cấu hình tốt nhất trong mẫu xếp dưới "
            "trung vị ngoài mẫu.",
        ),
        "wrong": (
            (
                "There is a 70% chance that the strategy will make money.",
                "Có 70% khả năng chiến lược sẽ có lãi.",
            ),
            (
                "70% of the parameters are redundant and can be removed.",
                "70% tham số là dư thừa và có thể bỏ.",
            ),
            (
                "The Sharpe ratio is overstated by exactly 70%.",
                "Sharpe bị phóng đại đúng 70%.",
            ),
        ),
        "why": (
            "PBO is the share of combinatorial splits in which the in-sample winner ends up "
            "below the median out of sample.",
            "PBO là tỷ lệ các cách chia tổ hợp mà người thắng trong mẫu lại nằm dưới trung vị "
            "ngoài mẫu.",
        ),
    },
    {
        "key": "of_peak",
        "topic": "overfitting",
        "source": "vietquant fast.sweep parameter surface; docs/methodology.md",
        "q": (
            "Which parameter surface is the stronger warning of overfitting?",
            "Bề mặt tham số nào là cảnh báo quá khớp mạnh hơn?",
        ),
        "right": (
            "A single sharp peak, where neighbouring parameter values perform much worse.",
            "Một đỉnh nhọn duy nhất, nơi các giá trị tham số lân cận kém hơn nhiều.",
        ),
        "wrong": (
            (
                "A broad plateau where many neighbouring values perform similarly.",
                "Một vùng phẳng rộng nơi nhiều giá trị lân cận cho kết quả tương tự.",
            ),
            (
                "A surface that is positive everywhere but small.",
                "Một bề mặt dương ở mọi nơi nhưng nhỏ.",
            ),
            (
                "A surface whose best value sits at the edge of the grid.",
                "Một bề mặt có giá trị tốt nhất nằm ở biên của lưới.",
            ),
        ),
        "why": (
            "A result that vanishes with a small parameter change is likely fitted to noise.",
            "Kết quả biến mất khi tham số đổi nhẹ nhiều khả năng chỉ khớp với nhiễu.",
        ),
    },
    {
        "key": "of_lockbox_peek",
        "topic": "overfitting",
        "source": "vietquant.research.study LockboxSpent; lockbox_open force=true contaminates",
        "q": (
            "You looked at the sealed lockbox once, changed the strategy, and want to look "
            "again. What does VietQuant's lockbox discipline say?",
            "Bạn đã xem lockbox niêm phong một lần, sửa chiến lược và muốn xem lại. Kỷ luật "
            "lockbox của VietQuant nói gì?",
        ),
        "right": (
            "The second open is refused; forcing it is recorded and marks the study contaminated.",
            "Lần mở thứ hai bị từ chối; ép mở sẽ được ghi lại và đánh dấu nghiên cứu là bị nhiễm.",
        ),
        "wrong": (
            (
                "It is allowed as long as the second configuration is better.",
                "Được phép, miễn là cấu hình thứ hai tốt hơn.",
            ),
            (
                "It is allowed, but the trial count is reset to zero.",
                "Được phép, nhưng số lần thử được đặt lại về không.",
            ),
            (
                "It is allowed once per day.",
                "Được phép mỗi ngày một lần.",
            ),
        ),
        "why": (
            "A holdout seen twice is no longer held out.",
            "Một holdout đã xem hai lần thì không còn là holdout.",
        ),
    },
    # ------------------------------------------------------------------ Vietnamese rules
    {
        "key": "vn_t2_sell",
        "topic": "vn_settlement",
        "source": "vietquant.markets get_market('vn.hose').settlement_days; trapbench settlement",
        "q": (
            "A backtest buys a HOSE stock at today's close and sells it at tomorrow's open. "
            "What does a realistic HOSE simulation do with that sell?",
            "Một backtest mua cổ phiếu HOSE ở giá đóng cửa hôm nay và bán ở giá mở cửa ngày "
            "mai. Mô phỏng HOSE thực tế xử lý lệnh bán đó thế nào?",
        ),
        "right": (
            "Reject it: shares bought on day D can be sold only from D+2.",
            "Từ chối: cổ phiếu được mua vào ngày D chỉ bán được từ D+2.",
        ),
        "wrong": (
            (
                "Fill it, because Vietnamese stocks settle on T+0.",
                "Khớp lệnh, vì cổ phiếu Việt Nam thanh toán T+0.",
            ),
            (
                "Fill it at a penalty price 3% worse.",
                "Khớp lệnh với mức giá xấu hơn 3% như một khoản phạt.",
            ),
            (
                "Convert it into a short sale.",
                "Chuyển thành lệnh bán khống.",
            ),
        ),
        "why": (
            "Short selling is not allowed and unsettled shares cannot be sold, so the order waits.",
            "Không được bán khống và cổ phiếu chưa về tài khoản không bán được, nên lệnh phải chờ.",
        ),
    },
    {
        "key": "vn_rule_dates",
        "topic": "vn_settlement",
        "source": "vietquant.markets.get_rulebook('vn.hose'); trapbench rule_change",
        "q": (
            "A backtest covers HOSE trades in 2021 and applies the current settlement cycle "
            "to every date. What is the flaw?",
            "Một backtest bao phủ giao dịch HOSE năm 2021 và áp dụng chu kỳ thanh toán hiện "
            "tại cho mọi ngày. Sai sót là gì?",
        ),
        "right": (
            "Rules change over time (shares became sellable from T+2 only on 2022-08-29); "
            "each trade date needs the rules in force then.",
            "Quy định thay đổi theo thời gian (cổ phiếu chỉ bán được từ T+2 kể từ 2022-08-29); "
            "mỗi ngày giao dịch cần quy định có hiệu lực lúc đó.",
        ),
        "wrong": (
            (
                "None: exchange rules never change.",
                "Không có: quy định của sở giao dịch không bao giờ thay đổi.",
            ),
            (
                "The flaw is only that 2021 is before HOSE existed.",
                "Sai sót chỉ là năm 2021 nằm trước khi HOSE ra đời.",
            ),
            (
                "Applying today's rules is conservative, so results can only be understated.",
                "Áp dụng quy định hiện tại là thận trọng nên kết quả chỉ có thể bị đánh giá thấp.",
            ),
        ),
        "why": (
            "VietQuant serves effective-dated rulebooks so a backtest can apply the version "
            "of each trade date.",
            "VietQuant cung cấp sổ quy tắc theo ngày hiệu lực để backtest áp dụng phiên bản "
            "của từng ngày giao dịch.",
        ),
    },
    {
        "key": "vn_locked_limit",
        "topic": "vn_bands",
        "source": "vietquant.backtest market rules (locked bars); trapbench limit_lock",
        "q": (
            "A HOSE stock closes at its ceiling price with open = high = low = close. A backtest "
            "buys at that day's open. What is wrong?",
            "Một cổ phiếu HOSE đóng cửa ở giá trần với giá mở = cao = thấp = đóng. Backtest "
            "mua ở giá mở cửa của ngày đó. Sai ở đâu?",
        ),
        "right": (
            "On a locked-ceiling bar there are no sellers, so a buy order would not fill.",
            "Ở phiên khoá trần không có bên bán, nên lệnh mua sẽ không khớp.",
        ),
        "wrong": (
            (
                "Nothing: the open price is always available to buyers.",
                "Không sai: giá mở cửa luôn có sẵn cho người mua.",
            ),
            (
                "The buy fills but pays a higher tick.",
                "Lệnh mua khớp nhưng phải trả cao hơn một bước giá.",
            ),
            (
                "The buy fills only if the order is above 100 shares.",
                "Lệnh mua chỉ khớp nếu trên 100 cổ phiếu.",
            ),
        ),
        "why": (
            "A locked bar fills no buys; a day order lapses.",
            "Phiên khoá trần không khớp lệnh mua nào; lệnh trong ngày hết hiệu lực.",
        ),
    },
    {
        "key": "vn_price_units",
        "topic": "vn_bands",
        "source": "vietquant.markets.vn.to_vnd (feeds quote in thousands of VND)",
        "q": (
            "A data feed shows the price 25.35 for a HOSE stock. Before applying the tick "
            "ladder and the band, what must be done?",
            "Một nguồn dữ liệu hiển thị giá 25,35 cho cổ phiếu HOSE. Trước khi áp dụng bước "
            "giá và biên độ cần làm gì?",
        ),
        "right": (
            "Convert to VND: the feed quotes thousands, so the price is 25,350 VND.",
            "Đổi sang đồng: nguồn dữ liệu quote theo nghìn đồng, nên giá là 25.350 đồng.",
        ),
        "wrong": (
            (
                "Nothing: apply the rules to 25.35 directly.",
                "Không cần: áp dụng quy tắc trực tiếp cho 25,35.",
            ),
            (
                "Multiply by 100, since the price is in dong cents.",
                "Nhân với 100, vì giá tính bằng xu.",
            ),
            (
                "Divide by 1,000, since the price is already in VND.",
                "Chia cho 1.000, vì giá đã tính bằng đồng.",
            ),
        ),
        "why": (
            "Tick sizes are in VND (10, 50, 100), so a price in thousands gives wrong steps "
            "and band limits.",
            "Bước giá tính bằng đồng (10, 50, 100), nên giá tính theo nghìn đồng cho bước giá "
            "và giá trần sàn sai.",
        ),
    },
)


def _static_items() -> list[Item]:
    items: list[Item] = []
    for spec in _STATIC:
        options = [spec["right"], *spec["wrong"]]
        order = shuffled(spec["key"], len(options))
        letter = LETTERS[order.index(0)]
        group = f"methods:{spec['key']}"
        for lang in LANGS:
            idx = 0 if lang == "en" else 1
            texts = [options[o][idx] for o in order]
            items.append(
                Item(
                    id=item_id("methods", group, lang),
                    category="methods",
                    lang=lang,
                    prompt=choice_prompt(spec["q"][idx], texts, lang),
                    system=SYSTEM[lang],
                    answer=Answer("choice", letter, options=tuple(LETTERS[: len(options)])),
                    group=group,
                    source=spec["source"],
                    meta={"topic": spec["topic"], "kind": "curated", "why": spec["why"][idx]},
                )
            )
    return items


# ---------------------------------------------------------------------- computed: deflated Sharpe

_DSR_SEEDS = (0, 1, 2)
_DSR_OBS_PER_YEAR = 252


def _dsr(annual_sharpe: float, years: float, trials: int) -> float:
    n = round(years * _DSR_OBS_PER_YEAR)
    value = deflated_sharpe_ratio(
        annual_sharpe / math.sqrt(_DSR_OBS_PER_YEAR), n, 0.0, 3.0, trials, 1.0 / n
    )
    if value is None:
        raise RuntimeError("deflated Sharpe undefined for an evalbench candidate")
    return value


def _dsr_candidates(seed: int) -> tuple[list[tuple[float, float, int]], int]:
    """Four ``(annual Sharpe, years, trials)`` candidates and the index of the highest DSR."""
    rng = random.Random(f"evalbench:v1:dsr:{seed}")
    for _ in range(10_000):
        cands = [
            (
                round(rng.uniform(0.8, 2.2), 1),
                float(rng.choice((2, 3, 4, 5, 6, 8, 10))),
                rng.choice((5, 10, 20, 50, 100, 250, 500, 1000)),
            )
            for _ in range(4)
        ]
        scores = [_dsr(*c) for c in cands]
        ranked = sorted(scores, reverse=True)
        if ranked[0] - ranked[1] >= 0.05 and 0.02 < ranked[0] < 0.98:
            return cands, scores.index(ranked[0])
    raise RuntimeError("no evalbench deflated-Sharpe candidate set found")


def _candidate_text(cand: tuple[float, float, int], lang: str) -> str:
    sharpe, years, trials = cand
    if lang == "vi":
        return (
            f"Sharpe hằng năm tốt nhất {f'{sharpe:.1f}'.replace('.', ',')} trong {years:.0f} "
            f"năm, chọn từ {f'{trials:,}'.replace(',', '.')} lần thử"
        )
    return (
        f"Best annualised Sharpe {sharpe:.1f} over {years:.0f} years, chosen among "
        f"{trials:,} trials"
    )


def _dsr_items() -> list[Item]:
    items: list[Item] = []
    for seed in _DSR_SEEDS:
        cands, best = _dsr_candidates(seed)
        group = f"methods:dsr_rank:{seed}"
        for lang in LANGS:
            options = [_candidate_text(c, lang) for c in cands]
            question = t(
                lang,
                "Four independent parameter searches on daily returns (252 days a year) each "
                "report only their best result. Assume no skill, normal returns and a "
                "cross-trial variance of the per-day Sharpe estimates of 1/n for n days. "
                "Which result has the highest deflated Sharpe probability?",
                "Bốn đợt tìm kiếm tham số độc lập trên lợi suất ngày (252 ngày một năm) chỉ báo "
                "cáo kết quả tốt nhất của mình. Giả sử không có kỹ năng, lợi suất chuẩn và "
                "phương sai chéo giữa các lần thử của Sharpe theo ngày là 1/n với n ngày. Kết "
                "quả nào có xác suất Sharpe giảm phát cao nhất?",
            )
            items.append(
                Item(
                    id=item_id("methods", group, lang),
                    category="methods",
                    lang=lang,
                    prompt=choice_prompt(question, options, lang),
                    system=SYSTEM[lang],
                    answer=Answer("choice", LETTERS[best], options=tuple(LETTERS[:4])),
                    group=group,
                    source="vietquant.analytics.deflated_sharpe_ratio",
                    meta={"topic": "multiple_testing", "kind": "computed", "seed": seed},
                )
            )
    return items


def build_items() -> list[Item]:
    return [*_static_items(), *_dsr_items()]
