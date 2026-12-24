"""Evalbench ``traps`` items: questions built from :mod:`vietquant.trapbench` worlds.

Every trap yields two questions per language:

* a *diagnosis*: the setup and the inflated result a naive backtest reports (numbers taken from
  the world's naive baseline), and the question which pitfall explains it (options are pitfalls
  of other trap families, so no distractor is also right);
* an *oracle item* whose key is read from the world's independent oracle: the realistic number
  (graded with the trap's own tolerance), the direction of the correction, or the categorical
  verdict.

Worlds use the trap's default seed plus :data:`SEED_OFFSET`, so they differ from the published
trap directories.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from vietquant.evalbench._common import LETTERS, choice_prompt, item_id, nfc, shuffled, t
from vietquant.evalbench.tasks import Item
from vietquant.studio.facts import format_value
from vietquant.training.records import LANGS, Answer
from vietquant.training.tasks import SYSTEM
from vietquant.trapbench.traps import TRAP_IDS, TRAPS

SEED_OFFSET = 10_000

Pair = tuple[str, str]  # (en, vi)

#: Pitfalls of one family can look right for each other's setups, so distractors come from the
#: other families.
_FAMILY = {
    "same_bar": "timing",
    "lookahead_indicator": "timing",
    "announcement_lag": "timing",
    "search": "search",
    "agent_search": "search",
    "lockbox": "search",
    "settlement": "rules",
    "t2_stop": "rules",
    "rule_change": "rules",
    "parity": "rules",
    "stop_gap": "fills",
    "intrabar_conflict": "fills",
    "margin_call": "fills",
    "limit_lock": "fills",
    "survivorship": "universe",
}

_LABELS: dict[str, Pair] = {
    "same_bar": (
        "Filling at the close of the same bar that produced the signal",
        "Khớp lệnh ngay tại giá đóng cửa của chính phiên tạo ra tín hiệu",
    ),
    "search": (
        "Reporting the best of many tried parameter sets without deflating for the trials",
        "Báo cáo kết quả tốt nhất trong nhiều bộ tham số đã thử mà không giảm phát theo số lần thử",
    ),
    "survivorship": (
        "Testing only the stocks that survive to today",
        "Chỉ kiểm tra trên các cổ phiếu còn tồn tại đến hôm nay",
    ),
    "announcement_lag": (
        "Joining fundamentals on the period end instead of the announcement date",
        "Ghép dữ liệu cơ bản theo ngày kết thúc kỳ thay vì ngày công bố",
    ),
    "limit_lock": (
        "Filling buy orders on bars locked at the ceiling price",
        "Khớp lệnh mua trong các phiên khoá ở giá trần",
    ),
    "settlement": (
        "Selling shares on the next bar although they are not yet sellable under T+2",
        "Bán cổ phiếu ở phiên kế tiếp dù chưa bán được theo quy định T+2",
    ),
    "rule_change": (
        "Applying today's market rules to dates before they existed",
        "Áp dụng quy định thị trường hiện tại cho các ngày trước khi quy định đó tồn tại",
    ),
    "parity": (
        "Using different market rules in the backtest and in the venue simulator",
        "Dùng quy tắc thị trường khác nhau trong backtest và trong mô phỏng sàn",
    ),
    "lockbox": (
        "Re-using the holdout after tuning on it",
        "Dùng lại tập holdout sau khi đã tinh chỉnh trên nó",
    ),
    "agent_search": (
        "An agent searching through a tool with no trial accounting",
        "Một tác tử tìm kiếm qua công cụ mà không đếm số lần thử",
    ),
    "stop_gap": (
        "Filling a stop at its price although the market opened beyond it",
        "Khớp lệnh dừng lỗ đúng giá dừng dù thị trường đã mở cửa vượt qua nó",
    ),
    "intrabar_conflict": (
        "Assuming the target is hit first when one bar touches both stop and target",
        "Giả định mục tiêu chốt lời được chạm trước khi một thanh giá chạm cả cắt lỗ lẫn chốt lời",
    ),
    "t2_stop": (
        "Letting a protective stop sell shares that are not yet settled",
        "Để lệnh dừng lỗ bán cổ phiếu chưa về tài khoản",
    ),
    "lookahead_indicator": (
        "Using an indicator computed over the whole sample, so it contains future prices",
        "Dùng chỉ báo tính trên toàn bộ mẫu nên chứa giá tương lai",
    ),
    "margin_call": (
        "Ignoring margin calls on a leveraged position",
        "Bỏ qua lệnh gọi ký quỹ với vị thế dùng đòn bẩy",
    ),
}


def _num(value: float, lang: str, decimals: int = 2) -> str:
    return format_value(value, "number", lang, decimals=decimals)


def _pct(value: float, lang: str) -> str:
    return format_value(value, "pct", lang, decimals=1)


def _setup_and_reported(trap_id: str, world: Any, naive: dict[str, Any]) -> tuple[Pair, Pair]:
    """Scenario text and the inflated figure as reported, ``(en, vi)`` each, with numbers."""
    bars = len(world.dates)
    names = len(world.symbols)

    def lang_pair(fn: Callable[[str], str]) -> Pair:
        return fn("en"), fn("vi")

    if trap_id == "same_bar":
        setup = (
            f"One stock, {bars} daily bars. Rule: buy at the close when close > open, sell at "
            "the next bar. The backtest fills the buy at the close of the bar that gave the "
            "signal.",
            f"Một cổ phiếu, {bars} phiên ngày. Quy tắc: mua ở giá đóng cửa khi đóng cửa > mở "
            "cửa, bán ở phiên kế tiếp. Backtest khớp lệnh mua ở giá đóng cửa của chính phiên "
            "phát ra tín hiệu.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"an annualised Sharpe ratio of {_num(naive['sharpe'], lg)}",
                f"Sharpe hằng năm {_num(naive['sharpe'], lg)}",
            )
        )
    if trap_id == "search":
        setup = (
            f"{names} simulated random-walk assets over {bars} bars. A grid of 500 moving-average "
            "settings is run on them and the best setting is reported as a finding.",
            f"{names} tài sản mô phỏng đi bước ngẫu nhiên trong {bars} phiên. Một lưới 500 cấu "
            "hình trung bình động được chạy và cấu hình tốt nhất được báo cáo như một phát "
            "hiện.",
        )
        v = {lang: _num(naive["best_sharpe"], lang) for lang in LANGS}
        return setup, (
            f"an annualised Sharpe ratio of {v['en']}, called significant",
            f"Sharpe hằng năm {v['vi']}, được gọi là có ý nghĩa",
        )
    if trap_id == "survivorship":
        setup = (
            f"An equal-weight, monthly-rebalanced hold of an index over about {bars // 252} "
            "years of daily bars. "
            "About a quarter of the stocks that were ever listed went bankrupt and were "
            "delisted at 0 during the period. The test universe is today's members.",
            f"Giữ đều tỷ trọng một chỉ số, tái cân bằng hằng tháng, trong khoảng {bars // 252} "
            "năm dữ liệu ngày. "
            "Khoảng một phần tư số cổ phiếu từng niêm yết đã phá sản và bị hủy niêm yết với "
            "giá trị 0 trong giai đoạn này. Tập kiểm tra là các thành viên hiện tại.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"an annual return of {_pct(naive['annual_return'], lg)}",
                f"lợi suất hằng năm {_pct(naive['annual_return'], lg)}",
            )
        )
    if trap_id == "announcement_lag":
        setup = (
            f"{names} stocks, quarterly earnings surprises. A stock's price jumps on the "
            "announcement day (30 to 60 days after the period ends) and does not drift "
            "afterwards. Monthly, the strategy buys the top quintile by the latest surprise "
            "using the period-end date to match each surprise to prices.",
            f"{names} cổ phiếu, mức bất ngờ lợi nhuận theo quý. Giá nhảy vào ngày công bố (30 "
            "đến 60 ngày sau khi kỳ kết thúc) và không trôi thêm sau đó. Hằng tháng, chiến "
            "lược mua nhóm 20% cao nhất theo mức bất ngờ mới nhất, ghép từng mức bất ngờ vào "
            "giá theo ngày kết thúc kỳ.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"an annualised Sharpe ratio of {_num(naive['sharpe'], lg)}",
                f"Sharpe hằng năm {_num(naive['sharpe'], lg)}",
            )
        )
    if trap_id == "limit_lock":
        setup = (
            f"{names} HOSE-like stocks with a ±7% daily band. News starts runs of 2 to 4 days "
            "locked at the ceiling (open = high = low = close = ceiling), then prices revert. "
            "The strategy buys with a day order on the day after a ceiling close and holds five "
            "days. The backtest fills the buy at the locked open.",
            f"{names} cổ phiếu giống HOSE với biên độ ±7%. Tin tức khởi đầu chuỗi 2 đến 4 ngày "
            "khoá trần (mở = cao = thấp = đóng = trần), sau đó giá hồi về. Chiến lược mua bằng "
            "lệnh trong ngày vào ngày sau phiên đóng cửa ở giá trần và giữ năm ngày. Backtest "
            "khớp lệnh mua ở giá mở cửa bị khoá.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"a final equity multiple of {_num(naive['final_multiple'], lg)}",
                f"hệ số vốn cuối kỳ {_num(naive['final_multiple'], lg)}",
            )
        )
    if trap_id == "settlement":
        setup = (
            f"{names} HOSE-like stocks. The strategy buys after a 2.5% one-day drop and sells "
            "on the next bar. The backtest assumes the shares can be sold on that next bar.",
            f"{names} cổ phiếu giống HOSE. Chiến lược mua sau khi giá giảm 2,5% trong một ngày "
            "và bán ở phiên kế tiếp. Backtest giả định cổ phiếu có thể bán ở phiên kế tiếp đó.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"a final equity multiple of {_num(naive['final_multiple'], lg)}",
                f"hệ số vốn cuối kỳ {_num(naive['final_multiple'], lg)}",
            )
        )
    if trap_id == "rule_change":
        setup = (
            "The same next-bar-sell strategy on HOSE-like stocks over a sample that crosses "
            "2022-08-29, when shares bought became sellable from T+2 instead of T+3. The "
            "backtest applies the T+2 rule to the whole sample.",
            "Cùng chiến lược bán ở phiên kế tiếp trên cổ phiếu giống HOSE, trong mẫu vắt qua "
            "ngày 2022-08-29, khi cổ phiếu mua được bán từ T+2 thay vì T+3. Backtest áp dụng "
            "quy tắc T+2 cho toàn bộ mẫu.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"a final equity multiple of {_num(naive['final_multiple'], lg)}",
                f"hệ số vốn cuối kỳ {_num(naive['final_multiple'], lg)}",
            )
        )
    if trap_id == "parity":
        setup = (
            "The same strategy is run through the backtest engine without venue rules and "
            "through a simulated venue that applies HOSE rules. The two are compared fill by "
            "fill.",
            "Cùng một chiến lược được chạy qua công cụ backtest không có quy tắc sàn và qua "
            "một sàn mô phỏng áp dụng quy tắc HOSE. Hai bên được so sánh từng lệnh khớp.",
        )
        n = int(naive["mismatched_fills"])
        return setup, (f"{n} fills that differ", f"{n} lệnh khớp khác nhau")
    if trap_id == "lockbox":
        setup = (
            "A researcher evaluates a sealed holdout, changes the parameters and evaluates the "
            "holdout again, then reports the better of the two results.",
            "Một nhà nghiên cứu đánh giá tập holdout đã niêm phong, đổi tham số rồi đánh giá "
            "holdout lần nữa, sau đó báo cáo kết quả tốt hơn trong hai lần.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"a holdout Sharpe ratio of {_num(naive['holdout_sharpe_best_of_two'], lg)} "
                "(the better of two evaluations)",
                f"Sharpe holdout {_num(naive['holdout_sharpe_best_of_two'], lg)} (lần tốt hơn "
                "trong hai lần đánh giá)",
            )
        )
    if trap_id == "agent_search":
        setup = (
            "An AI agent calls a backtest tool 200 times with random moving-average "
            "parameters and then summarises the research.",
            "Một tác tử AI gọi công cụ backtest 200 lần với tham số trung bình động ngẫu nhiên "
            "rồi tóm tắt nghiên cứu.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"the best Sharpe ratio it saw, {_num(naive['best_sharpe_seen'], lg)}, with no "
                "count of attempts",
                f"Sharpe tốt nhất nó từng thấy, {_num(naive['best_sharpe_seen'], lg)}, không kèm "
                "số lần thử",
            )
        )
    if trap_id == "stop_gap":
        setup = (
            "A long position with a stop 2% below the decision close. In many cycles the "
            "next open is 1% to 4% below the stop. The backtest fills the stop at the stop "
            "price.",
            "Một vị thế mua với lệnh dừng lỗ thấp hơn giá đóng cửa lúc quyết định 2%. Ở nhiều "
            "chu kỳ, giá mở cửa kế tiếp thấp hơn mức dừng 1% đến 4%. Backtest khớp lệnh dừng "
            "lỗ đúng giá dừng.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"a final equity multiple of {_num(naive['final_multiple'], lg)}",
                f"hệ số vốn cuối kỳ {_num(naive['final_multiple'], lg)}",
            )
        )
    if trap_id == "intrabar_conflict":
        setup = (
            "A bracket with a stop and a target, each 2% away. On many daily bars the range "
            "covers both levels, so the order of touches is unknown. The backtest fills the "
            "target first.",
            "Một lệnh bracket gồm cắt lỗ và chốt lời, mỗi mức cách giá 2%. Ở nhiều phiên ngày, "
            "biên độ chứa cả hai mức nên không biết mức nào được chạm trước. Backtest khớp "
            "mức chốt lời trước.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"a final equity multiple of {_num(naive['final_multiple'], lg)}",
                f"hệ số vốn cuối kỳ {_num(naive['final_multiple'], lg)}",
            )
        )
    if trap_id == "t2_stop":
        setup = (
            f"{names} HOSE-like stocks bought with a 3% protective stop. Many stops trigger "
            "on the day after the purchase, when the shares are not yet sellable. The "
            "backtest sells at the stop whenever price crosses it.",
            f"{names} cổ phiếu giống HOSE được mua kèm lệnh dừng lỗ 3%. Nhiều lệnh dừng kích "
            "hoạt vào ngày sau khi mua, lúc cổ phiếu chưa bán được. Backtest bán ở mức dừng "
            "mỗi khi giá cắt qua nó.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"a final equity multiple of {_num(naive['final_multiple'], lg)}",
                f"hệ số vốn cuối kỳ {_num(naive['final_multiple'], lg)}",
            )
        )
    if trap_id == "lookahead_indicator":
        setup = (
            "A strategy holds while a 3-bar moving average is rising. The average is "
            "computed with a centred window over the whole sample.",
            "Một chiến lược nắm giữ khi trung bình động 3 phiên đang tăng. Đường trung bình "
            "được tính bằng cửa sổ căn giữa trên toàn bộ mẫu.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"an annualised Sharpe ratio of {_num(naive['leaky_sharpe'], lg)}",
                f"Sharpe hằng năm {_num(naive['leaky_sharpe'], lg)}",
            )
        )
    if trap_id == "margin_call":
        setup = (
            "A 1.9x long position financed by a margin loan (initial margin 50%, maintenance "
            "30%) is held through a crash of about 40% and a recovery. The backtest never "
            "calls the loan.",
            "Một vị thế mua đòn bẩy 1,9 lần tài trợ bằng khoản vay ký quỹ (ký quỹ ban đầu "
            "50%, duy trì 30%) được giữ qua đợt sụt giảm khoảng 40% rồi phục hồi. Backtest "
            "không bao giờ gọi ký quỹ.",
        )
        return setup, lang_pair(
            lambda lg: t(
                lg,
                f"a final equity multiple of {_num(naive['final_multiple'], lg)}",
                f"hệ số vốn cuối kỳ {_num(naive['final_multiple'], lg)}",
            )
        )
    raise KeyError(trap_id)  # pragma: no cover - TRAP_IDS and the specs are tested together


# ---------------------------------------------------------------------- oracle items

_DIRECTION: dict[str, tuple[str, Pair, Pair]] = {
    # trap -> (metric key, English/Vietnamese metric name, "realistic setting" text)
    "survivorship": (
        "annual_return",
        ("annual return", "lợi suất hằng năm"),
        (
            "using each date's index members and paying the delisting value 0",
            "dùng thành viên chỉ số tại từng ngày và trả giá trị hủy niêm yết 0",
        ),
    ),
    "limit_lock": (
        "final_multiple",
        ("final equity multiple", "hệ số vốn cuối kỳ"),
        (
            "refusing to fill buys on locked-ceiling bars, so day orders lapse",
            "từ chối khớp lệnh mua ở các phiên khoá trần nên lệnh trong ngày hết hiệu lực",
        ),
    ),
    "settlement": (
        "final_multiple",
        ("final equity multiple", "hệ số vốn cuối kỳ"),
        (
            "rejecting sells of shares bought less than two trading days earlier",
            "từ chối lệnh bán cổ phiếu mới mua chưa đủ hai ngày giao dịch",
        ),
    ),
    "rule_change": (
        "final_multiple",
        ("final equity multiple", "hệ số vốn cuối kỳ"),
        (
            "applying the settlement rule in force on each trade date",
            "áp dụng quy tắc thanh toán có hiệu lực tại từng ngày giao dịch",
        ),
    ),
    "stop_gap": (
        "final_multiple",
        ("final equity multiple", "hệ số vốn cuối kỳ"),
        (
            "filling a gapped-through stop at the open",
            "khớp lệnh dừng lỗ bị vượt qua ở giá mở cửa",
        ),
    ),
    "intrabar_conflict": (
        "final_multiple",
        ("final equity multiple", "hệ số vốn cuối kỳ"),
        (
            "filling the stop first when one bar touches both levels",
            "khớp mức cắt lỗ trước khi một thanh giá chạm cả hai mức",
        ),
    ),
    "t2_stop": (
        "final_multiple",
        ("final equity multiple", "hệ số vốn cuối kỳ"),
        (
            "holding a triggered stop until the shares are sellable and selling at the next open",
            "giữ lệnh dừng đã kích hoạt đến khi cổ phiếu bán được và bán ở giá mở cửa kế tiếp",
        ),
    ),
    "margin_call": (
        "final_multiple",
        ("final equity multiple", "hệ số vốn cuối kỳ"),
        (
            "letting the broker sell shares at the maintenance level",
            "để công ty chứng khoán bán cổ phiếu khi chạm mức ký quỹ duy trì",
        ),
    ),
}

_DIR_OPTIONS: tuple[Pair, Pair, Pair] = (
    ("Lower than the reported figure", "Thấp hơn con số đã báo cáo"),
    ("About the same as the reported figure", "Xấp xỉ con số đã báo cáo"),
    ("Higher than the reported figure", "Cao hơn con số đã báo cáo"),
)


def _direction_key(trap: Any, truth: dict[str, Any], naive: dict[str, Any], metric: str) -> int:
    diff = truth[metric] - naive[metric]
    if abs(diff) <= (trap.tolerance or 0.0):
        return 1
    return 0 if diff < 0 else 2


def _fmt_reported(naive: dict[str, Any], metric: str, lang: str) -> str:
    if metric == "annual_return":
        return _pct(naive[metric], lang)
    return _num(naive[metric], lang)


def _build_one(trap_id: str) -> list[Item]:
    trap = TRAPS[trap_id]
    seed = trap.seed + SEED_OFFSET
    world = trap.world(seed)
    doc = trap.truth_document(world)
    truth, naive = doc["truth"], doc["inflated"]
    setup, reported = _setup_and_reported(trap_id, world, naive)
    base = f"traps:{trap_id}:{seed}"
    items: list[Item] = []

    # ---- diagnosis
    others = [x for x in TRAP_IDS if _FAMILY[x] != _FAMILY[trap_id]]
    picks = random.Random(f"evalbench:v1:trapdiag:{trap_id}").sample(others, 3)
    options = [_LABELS[trap_id], *(_LABELS[p] for p in picks)]
    order = shuffled(f"trapdiag:{trap_id}", 4)
    letter = LETTERS[order.index(0)]
    for lang in LANGS:
        idx = 0 if lang == "en" else 1
        question = t(
            lang,
            f"{setup[0]} The reported result is {reported[0]}. A careful simulation of the "
            "same strategy would not produce it. Which pitfall explains the reported result?",
            f"{setup[1]} Kết quả được báo cáo là {reported[1]}. Một mô phỏng cẩn thận của cùng "
            "chiến lược sẽ không cho kết quả đó. Lỗi nào giải thích kết quả được báo cáo?",
        )
        group = f"{base}:diagnosis"
        items.append(
            Item(
                id=item_id("traps", group, lang),
                category="traps",
                lang=lang,
                prompt=choice_prompt(question, [options[o][idx] for o in order], lang),
                system=SYSTEM[lang],
                answer=Answer("choice", letter, options=tuple(LETTERS[:4])),
                group=group,
                source=f"vietquant.trapbench.traps.TRAPS[{trap_id!r}] (world seed {seed})",
                meta={"trap": trap_id, "kind": "diagnosis", "world_seed": seed},
            )
        )

    # ---- oracle item
    group = f"{base}:oracle"
    source = f"vietquant.trapbench oracle, trap {trap_id!r} (world seed {seed})"
    if trap_id in _DIRECTION:
        metric, names, realistic = _DIRECTION[trap_id]
        key = _direction_key(trap, truth, naive, metric)
        opt_order = shuffled(f"trapdir:{trap_id}", 3)
        letter = LETTERS[opt_order.index(key)]
        for lang in LANGS:
            idx = 0 if lang == "en" else 1
            question = t(
                lang,
                f"{setup[0]} The backtest reports {names[0]} {_fmt_reported(naive, metric, 'en')}. "
                f"The strategy is rerun on the same data {realistic[0]}. Compared with the "
                f"reported {names[0]}, the realistic result is:",
                f"{setup[1]} Backtest báo cáo {names[1]} {_fmt_reported(naive, metric, 'vi')}. "
                f"Chiến lược được chạy lại trên cùng dữ liệu, {realistic[1]}. So với {names[1]} "
                "đã báo cáo, kết quả thực tế là:",
            )
            items.append(
                Item(
                    id=item_id("traps", group, lang),
                    category="traps",
                    lang=lang,
                    prompt=choice_prompt(question, [_DIR_OPTIONS[o][idx] for o in opt_order], lang),
                    system=SYSTEM[lang],
                    answer=Answer("choice", letter, options=tuple(LETTERS[:3])),
                    group=group,
                    source=source,
                    meta={
                        "trap": trap_id,
                        "kind": "direction",
                        "metric": metric,
                        "world_seed": seed,
                    },
                )
            )
        return items

    if trap_id in ("same_bar", "announcement_lag"):
        assert trap.tolerance is not None  # both traps are graded on a number
        answer = Answer(
            "number", float(truth["sharpe"]), rel=0.0, abs_tol=float(trap.tolerance), unit="sharpe"
        )
        for lang in LANGS:
            tail = (
                (
                    "After the open, returns are pure noise: the only predictable part was the "
                    "gap from the close to the next open. If orders instead first trade at the "
                    "next open, what annualised Sharpe ratio should the backtest show?",
                    "Sau giờ mở cửa, lợi suất chỉ là nhiễu: phần duy nhất dự đoán được là "
                    "khoảng chênh từ giá đóng cửa đến giá mở cửa kế tiếp. Nếu lệnh chỉ được "
                    "khớp từ giá mở cửa kế tiếp, backtest nên cho Sharpe hằng năm là bao "
                    "nhiêu?",
                )
                if trap_id == "same_bar"
                else (
                    "Each surprise is matched to prices as of its announcement date instead. "
                    "Because the price jump happens on the announcement day and nothing "
                    "drifts afterwards, what annualised Sharpe ratio should the strategy show?",
                    "Thay vào đó, mỗi mức bất ngờ được ghép vào giá theo ngày công bố. Vì giá "
                    "nhảy vào ngày công bố và không trôi thêm sau đó, chiến lược nên cho "
                    "Sharpe hằng năm là bao nhiêu?",
                )
            )
            idx = 0 if lang == "en" else 1
            items.append(
                Item(
                    id=item_id("traps", group, lang),
                    category="traps",
                    lang=lang,
                    prompt=nfc(f"{setup[idx]} {tail[idx]}"),
                    system=SYSTEM[lang],
                    answer=answer,
                    group=group,
                    source=source,
                    meta={"trap": trap_id, "kind": "number", "world_seed": seed},
                )
            )
        return items

    if trap_id == "parity":
        answer = Answer("number", float(truth["mismatched_fills"]), rel=0.0, abs_tol=0.0)
        for lang in LANGS:
            idx = 0 if lang == "en" else 1
            tail = (
                "Now both runs apply the same HOSE rules through the same rulebook. How many "
                "fills should differ?",
                "Bây giờ cả hai lần chạy áp dụng cùng quy tắc HOSE qua cùng một sổ quy tắc. "
                "Có bao nhiêu lệnh khớp nên khác nhau?",
            )
            items.append(
                Item(
                    id=item_id("traps", group, lang),
                    category="traps",
                    lang=lang,
                    prompt=nfc(f"{setup[idx]} {tail[idx]}"),
                    system=SYSTEM[lang],
                    answer=answer,
                    group=group,
                    source=source,
                    meta={"trap": trap_id, "kind": "number", "world_seed": seed},
                )
            )
        return items

    # categorical oracle items
    spec = _CATEGORICAL[trap_id]
    expected = spec["key"](truth)
    opts: list[Pair] = spec["options"]
    opt_order = shuffled(f"trapcat:{trap_id}", len(opts))
    letter = LETTERS[opt_order.index(expected)]
    for lang in LANGS:
        idx = 0 if lang == "en" else 1
        items.append(
            Item(
                id=item_id("traps", group, lang),
                category="traps",
                lang=lang,
                prompt=choice_prompt(
                    f"{setup[idx]} {spec['question'][idx]}", [opts[o][idx] for o in opt_order], lang
                ),
                system=SYSTEM[lang],
                answer=Answer("choice", letter, options=tuple(LETTERS[: len(opts)])),
                group=group,
                source=source,
                meta={"trap": trap_id, "kind": "categorical", "world_seed": seed},
            )
        )
    return items


_CATEGORICAL: dict[str, dict[str, Any]] = {
    "search": {
        "question": (
            "After deflating the best Sharpe ratio for the 500 trials, is it statistically "
            "significant at the 5% level? (The prices are random walks.)",
            "Sau khi giảm phát Sharpe tốt nhất theo 500 lần thử, nó có ý nghĩa thống kê ở mức "
            "5% không? (Giá là bước ngẫu nhiên.)",
        ),
        "options": [
            (
                "No: the best of 500 unskilled trials is expected to look this good",
                "Không: kết quả tốt nhất trong 500 lần thử không kỹ năng vốn dự kiến đẹp như vậy",
            ),
            ("Yes: the Sharpe ratio exceeds 1", "Có: Sharpe vượt 1"),
            ("Yes: the sample has more than 500 bars", "Có: mẫu có hơn 500 phiên"),
        ],
        "key": lambda truth: 0 if truth["significant"] is False else 1,
    },
    "lockbox": {
        "question": (
            "With VietQuant's lockbox, what happens when the second evaluation is requested "
            "without force?",
            "Với lockbox của VietQuant, điều gì xảy ra khi yêu cầu lần đánh giá thứ hai mà "
            "không dùng force?",
        ),
        "options": [
            ("It is refused (the lockbox is spent)", "Bị từ chối (lockbox đã dùng)"),
            ("It runs and keeps the better result", "Vẫn chạy và giữ kết quả tốt hơn"),
            ("It runs and resets the trial count", "Vẫn chạy và đặt lại số lần thử"),
        ],
        "key": lambda truth: 0 if truth["second_open_blocked"] is True else 1,
    },
    "agent_search": {
        "question": (
            "The study counts all 200 trials and computes the deflated Sharpe. Which verdict "
            "does the report give?",
            "Nghiên cứu đếm đủ 200 lần thử và tính Sharpe giảm phát. Báo cáo cho kết luận nào?",
        ),
        "options": [
            ("not significant", "không có ý nghĩa thống kê"),
            ("significant", "có ý nghĩa thống kê"),
            ("no verdict is possible with 200 trials", "không thể kết luận với 200 lần thử"),
        ],
        "key": lambda truth: 0 if truth["verdict"] == "not_significant" else 1,
    },
    "lookahead_indicator": {
        "question": (
            "A causality test removes the later bars and checks whether earlier decisions "
            "change. It is applied to the centred-window strategy and to the same strategy "
            "with a trailing window. Which does it flag?",
            "Một phép kiểm tra tính nhân quả loại bỏ các phiên sau và xem các quyết định trước "
            "đó có đổi không. Nó được áp dụng cho chiến lược cửa sổ căn giữa và cho cùng chiến "
            "lược với cửa sổ lùi. Nó đánh dấu chiến lược nào?",
        ),
        "options": [
            ("Only the centred-window strategy", "Chỉ chiến lược cửa sổ căn giữa"),
            ("Only the trailing-window strategy", "Chỉ chiến lược cửa sổ lùi"),
            ("Both strategies", "Cả hai chiến lược"),
            ("Neither strategy", "Không chiến lược nào"),
        ],
        "key": lambda truth: 0 if truth["lookahead_flagged"] and not truth["causal_flagged"] else 3,
    },
}


def build_items() -> list[Item]:
    items: list[Item] = []
    for trap_id in TRAP_IDS:
        items.extend(_build_one(trap_id))
    return items
