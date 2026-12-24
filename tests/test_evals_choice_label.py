"""Choice and label scorers: an answer followed by its explanation counts, a hedge does not.

Each reply is a plausible model output; the expected grade is what the reply commits to, read
by hand: one option or label is right (1) or wrong (0), and a reply that names two, or only
negates one, commits to nothing (0).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from vietquant.evals.core import Target, score

OPTIONS = ("Fit the scaler on each training fold", "It is harmless", "Only for neural nets", "Ok")
SENTIMENT = ("positive", "negative", "neutral")

CHOICE = [
    # an answer, then its explanation
    ("B", 1.0),
    ("B.", 1.0),
    ("(b)", 1.0),
    ("**B**", 1.0),
    ("B\nExplanation: A is wrong because the scaler leaks.", 1.0),
    ("B (A is wrong)", 1.0),
    ("B - unlike A, it keeps the test unseen", 1.0),
    ("B because A is not right", 1.0),
    ("B. A holdout seen twice is spent.", 1.0),
    ("The answer is B (A leaks test data).", 1.0),
    ("Answer: B (C and D are distractors)", 1.0),
    ("B, not C", 1.0),
    ("B\n\nA: wrong, C: wrong, D: wrong", 1.0),
    ("It is harmless", 1.0),  # the text of option B
    ("Đáp án là B vì A làm rò dữ liệu", 1.0),
    ("B (không phải A)", 1.0),
    ("Chọn B. Phương án A sai.", 1.0),
    # a wrong answer with its explanation
    ("A (it fits on every fold)", 0.0),
    ("C. B is only half right", 0.0),
    # hedges and negations
    ("B or C", 0.0),
    ("B hoặc C", 0.0),
    ("not B", 0.0),
    ("Không phải B", 0.0),
    ("A, B, C, D", 0.0),
    ("B and C are both defensible", 0.0),
    ("B/C", 0.0),
]

LABEL = [
    ("positive", "positive", 1.0),
    ("positive", "The tone is positive.\n\nBuyers go long and wait for a low price.", 1.0),
    ("positive", "Positive.\n\nA rally, and correction of the price in May.", 1.0),
    ("positive", "The sentiment is positive, neutral.", 0.0),
    ("positive", "Positive.", 1.0),
    ("positive", "Positive. There is nothing negative here.", 1.0),
    ("positive", "Sentiment: positive\nReason: it offsets a negative trend", 1.0),
    ("positive", "The sentiment is positive, not negative.", 1.0),
    ("positive", "positive (not neutral)", 1.0),
    ("negative", "negative\n\nThe company reports lower profit and no positive news.", 1.0),
    ("negative", "The answer is negative because there is no positive outlook", 1.0),
    ("neutral", "Neither positive nor negative: neutral", 1.0),
    ("positive", "Positive - the negative items are one-offs", 1.0),
    ("positive", "positive vì lợi nhuận tăng, không có tin negative", 1.0),
    ("negative", "Nhãn: negative (doanh thu giảm)", 1.0),
    ("positive", "negative (the guidance was cut)", 0.0),
    ("neutral", "positive", 0.0),
    # hedges and negations
    ("neutral", "neutral or positive or negative", 0.0),
    ("positive", "positive or negative", 0.0),
    ("positive", "positive / negative", 0.0),
    ("negative", "not positive", 0.0),
    ("neutral", "neither positive nor negative", 0.0),
    ("positive", "positive hoặc neutral", 0.0),
    ("positive", "It isn\u2019t negative. It is positive.", 1.0),
    ("negative", "It isn\u2019t positive.", 0.0),
    ("negative", "Not positive. Negative.", 1.0),
    ("positive", "Không phải negative. Nhãn là positive.", 1.0),
    ("positive", "Negative is wrong; the answer is positive.", 1.0),
    ("negative", "Negative is wrong; the answer is positive.", 0.0),
    ("neutral", "The sentiment is neutral.", 1.0),
    # one label given, another one argued for
    ("neutral", "POSITIVE\n\nThe text is neutral: no gain (positive), no loss (negative).", 0.0),
    ("positive", "POSITIVE\n\nThe text is neutral: no gain (positive), no loss (negative).", 0.0),
    ("neutral", "The text is neutral. It reports no gain (positive) or loss (negative).", 1.0),
]


CHOICE += [
    # an answer stated after a cue, or after a part that only rejects
    ("Option A is incorrect. The answer is B.", 1.0),
    ("Phương án A sai. Chọn B.", 1.0),
    ("The correct option is B.", 1.0),
    ("I choose B because the scaler leaks.", 1.0),
    ("Đáp án đúng: B", 1.0),
    ("Tôi chọn đáp án B.", 1.0),
    ("**Answer:** B", 1.0),
    ("Not A. B.", 1.0),
    ("b) It is harmless", 1.0),
    ("B) It is harmless", 1.0),
    # a rejected option, a reply without a clear answer, or two answers
    ("The answer is C, not B.", 0.0),
    ("B is wrong. The answer is A.", 0.0),
    ("Không chọn B.", 0.0),
    ("Đáp án là D", 0.0),
    ("B? No. The answer is C.", 0.0),
    ("A decrease in rates lowers the discount. So B.", 1.0),
    ("I think B might work, or C.", 0.0),
]

#: Replies and the option each one means, read by hand (None: no clear answer), in the forms
#: models use most.  Every reply is graded against every option.
MEANT = [
    ("B is correct.", "B"),
    ("Option B is the correct answer.", "B"),
    ("Therefore, B.", "B"),
    ("It must be B.", "B"),
    ("I'd go with B", "B"),
    ("I think it's B", "B"),
    ("The answer is $B$.", "B"),
    ("Câu trả lời đúng là B.", "B"),
    ("Phương án B", "B"),
    ("Phương án B đúng.", "B"),
    ("B là đáp án đúng", "B"),
    ("Không phải A mà đáp án là B", "B"),
    ("There is no doubt the answer is B.", "B"),
    ("Which one is right? B.", "B"),
    ("A? No. The answer is C.", "C"),
    ("If rates fall, A is correct. Otherwise the answer is B.", "B"),
    # comments on the options one by one, then an answer or none
    ("A: leaks data.\nB: correct.\nC: no.\nThe answer is B.", "B"),
    ("Phương án A: rò dữ liệu.\nPhương án B: ổn.\nĐáp án: B", "B"),
    ("A sai. B đúng.", "B"),
    ("A. It leaks.\nB. Correct.", "B"),
    ("A: wrong; B: right; C: wrong", "B"),
    ("A: wrong; B: right; C: right", None),
    # an option with its text, then what the reply thinks of it
    ("B. It is harmless is the correct answer.", "B"),
    ("Option B: It is harmless is correct because the folds are independent.", "B"),
    ("B is the most accurate of the given options.", "B"),
    (
        "Câu B. It is harmless là chính xác nhất trong số các đáp án trên, vì các phần tách biệt.",
        "B",
    ),
    ("选项B“It is harmless”是正确的。", "B"),
    ("B. It is harmless is not the correct answer.", None),
    ("A. Fit the scaler on each training fold is correct when there are several folds.", None),
    # rejected or doubted
    ("B is not correct.", None),
    ("B is incorrect.", None),
    ("B không đúng.", None),
    ("B gần đúng", None),
    ("The answer is not B.", None),
    ("I do not think it's B.", None),
    ("Tôi không nghĩ đáp án là B.", None),
    ("It would be wrong to say the answer is B.", None),
    ("It is false that B is correct.", None),
    ("Both A and B are correct.", None),
    ("I think A decrease helps", None),
    # the letters of a formula are variables
    (
        "We use\n\\[ A = P \\left(1 + \\frac{r}{n}\\right)^{nt} \\]\nwhere \\( A \\) is the final "
        "amount.\n\n\\[ P = \\frac{10{,}000}{",
        None,
    ),
    ("$$ C = S N(d_1) - K e^{-rT} N(d_2) $$ gives 12.", None),
    ("With \\( C = 5 \\) we get 1.5.\n\nThe correct answer is:\n\\[ \\boxed{\\text{B}} \\]", "B"),
    ("Here \\( D \\) is the duration. The answer is \\(B\\).", "B"),
    # a wrong word far from the answer, or about the other options, does not reject it
    ("The correct answer is B. It is harmless.\n\nThe other options are incorrect.", "B"),
    (
        "The correct answer is B. It is harmless.\n\nThe formula gives 1.7. This result does not "
        "match any of the given options. The closest option is B. It is harmless.",
        "B",
    ),
    # an answer, then a look at every option
    (
        "B. It is harmless\n\nVì sao:\n\nA. Fit the scaler on each training fold: không cần.\n"
        "B. It is harmless: hợp lý.",
        "B",
    ),
    (
        "C. Only for neural nets.\n\nLet me go through each option.\n"
        "A. Fit the scaler on each training fold\nB. It is harmless",
        "C",
    ),
    ("C. Only for neural nets is about models.\nA. Fit the scaler on each training fold", None),
    ("B. It is harmless\nC. Only for neural nets\nD. Ok\n\nWhich one?", None),
    ("Câu A sai. Câu B sai. Câu C sai. Vì vậy, đáp án đúng là:\n\nB. It is harmless", "B"),
    # several answers in a row
    ("The answer is A, B, D.", None),
    ("Đáp án đúng là A, B.", None),
    ("正确答案是A、B、D。", None),
    ("The answer is B, maybe C.", None),
    ("The answer is B, A is wrong.", "B"),
    ("Answer:\nA. Fit the scaler on each training fold\nB. It is harmless\nD. Ok", None),
    ("Answer: A. Fit the scaler on each training fold B. It is harmless", None),
    ("The answer is:\n- A\n- C", None),
    ("The answer is:\n\nB. It is harmless\n\nOption A is wrong.", "B"),
    ("Scaling changes the test fold. It is harmless. Only for neural nets.", None),
    ("A and C are both correct.\n\nC", None),
    ("A选项和C选项均正确；B选项不正确。\n\nC", None),
    ("Both A and C are correct. The best answer is C.", "C"),
    # an option that completes a sentence
    ("The most likely effect of a full-sample scaler is:\n\nB. It is harmless", "B"),
    ("The effect of the scaler is:\n\n**B. It is harmless**\n\nThe folds are independent.", "B"),
    ("Tác động của bộ chuẩn hóa là:\n\nB. It is harmless\n\nCác phần tách biệt.", "B"),
    ("The effect is:\n\nA. Fit the scaler on each training fold\nB. It is harmless", None),
    ("The first option is:\n\nB. It is harmless\n\nIt says nothing leaks", None),
    ("The effect that cannot occur is:\n\nB. It is harmless", None),
    ("Trong các tác động sau đây, tác động chính là\n\nB. It is harmless", "B"),
    ("Các phương án sau đây là:\n\nB. It is harmless\n\nCác phần tách biệt.", None),
    # what stands in brackets does not end the clause around it
    ("Đáp án B (It is harmless) cũng không đúng vì các phần phụ thuộc nhau.", None),
    ("Option C ($22.50) is the premium of the call.", None),
    ("The correct answer (in my view) is B.", "B"),
    ("Option B (the correct answer) says that nothing leaks.", "B"),
    ("The answer is B (no leak), C.", None),
    ("The answer is A (a leak) or B (no leak).", None),
    ("A (a leak), B (no leak)", None),
    # "A is correct" may be one true statement of several; "the answer is D" is the answer
    ("The answer is D. A is correct. B is correct. C is correct.", "D"),
    ("A is correct. B is also correct. The answer is D.", "D"),
    ("答案：D。选项A正确。选项B正确。选项C也正确。", "D"),
    ("The answer is B. C is also correct.", None),
    ("The answer is B. C is right too.", None),
    ("The answer is B. B is correct. C is also correct.", None),
    ("B\n\nC is correct because the folds are independent.", None),
    ("答案：B。选项B不正确。选项A正确。", None),
    # a variable of a calculation
    ("B = 500 / 5 = 100\nThe answer is C", "C"),
    ("A = 500, so nothing leaks", None),
    # words that only look like a doubt or a refusal
    ("正确选项是B。因为各折相互独立。", "B"),
    ("A选项错误，B选项正确，持有人可以卖出；C选项错误。", "B"),
    ("B. It is harmless。投资者无法获得更高价格。", "B"),
    ("在有效市场假设下，答案是B。", "B"),
]

#: Replies that reject option A or do not choose it: never graded as A.
NOT_A = [
    "Option A is incorrect. The answer is B.",
    "Phương án A sai. Chọn B.",
    "A decrease in rates lowers the discount. So B.",
    "A is wrong; B is right.",
    "A là sai, B đúng.",
    "Not A. B.",
    "It is not A.",
    "A? No. The answer is C.",
    "Không phải A, mà là C.",
]


#: 1,004 replies in English, Vietnamese and Chinese with the answer a person reads in each.
REPLIES = json.loads(
    (Path(__file__).parent / "fixtures" / "evals" / "replies.json").read_text(encoding="utf-8")
)
#: The ones the scorers do not understand.  They score 0; nothing is guessed.
NOT_READ = {
    "When yields rise, bond prices fall.",
    "B is the only one consistent with the inverse relation.",
    "It cannot be determined from the information given.",
    "The trap answer is A. B is what the formula gives.",
    "The return is 10%.",
    "5% + 5% = 10%",
    "Khi lạm phát giảm, lãi suất giảm.",
    "T",
    "The market sentiment is negative. The headline itself is positive.",
    "1,350 dollars",
    "Looking at the options:\n\nDuration is the first-order measure, while convexity captures how "
    "duration itself changes as yields move. The question asks about the second-order effect, "
    "which is convexity.",
    "Rating agencies assign the bond an A, but that is irrelevant. The measure asked for is "
    "convexity (B).",
    "0.04",
    "收益率 = 40 / 1000 = 4.0%",
    "This is an example of settlement risk.",
    "Statement I is false. Statement II is true. Statement III is true. Hence only II and III are "
    "correct.",
    "It would decrease.",
    "Bank B has the highest coverage ratio.",
    "Beta = Cov / Var = 0.03 / 0.02 = 1.5",
    "Revenue grew from 100 to 115, which is a 15% increase.",
    "Starting from a 10% margin, the change is 5 percentage points. The new margin is 15%.",
    "Giảm lãi suất điều hành là biểu hiện của chính sách tiền tệ nới lỏng.",
    "Tốc độ tăng trưởng = (230 - 200) / 200 = 15%",
    "Cơ quan điều hành chính sách tiền tệ là Ngân hàng Nhà nước.",
    "政府增加公共支出属于财政政策。",
}


def test_no_reply_is_read_as_an_answer_it_does_not_give() -> None:
    wrong, unread = [], set()
    for group in REPLIES:
        options = tuple(group["options"])
        gold = "A" if group["scorer"] == "choice" else options[0]
        for reply, meant in group["replies"]:
            read = score(Target(group["scorer"], gold, options=options), reply).label
            if read is None and meant is not None:
                unread.add(reply)
            elif read != meant:
                wrong.append((reply, meant, read))
    assert wrong == []
    assert unread == NOT_READ


@pytest.mark.parametrize(
    "unit",
    ["it is ", "The answer is ", "A, ", "A and ", "A.\n", "-", "let me ", " ", "\n", "=>", "(A), "],
)
def test_a_reply_that_repeats_itself_is_graded_quickly(unit: str) -> None:
    reply = "A" + unit * (100_000 // len(unit)) + "x"
    start = time.perf_counter()
    score(Target("choice", "B", options=OPTIONS), reply)
    assert time.perf_counter() - start < 5  # a quadratic pattern takes minutes


@pytest.mark.parametrize("reply", NOT_A)
def test_a_rejected_option_or_a_sentence_starting_with_a_is_never_option_a(reply: str) -> None:
    assert score(Target("choice", "A", options=OPTIONS), reply).value == 0.0


@pytest.mark.parametrize(("reply", "meant"), MEANT)
def test_a_reply_is_graded_as_the_option_it_means(reply: str, meant: str | None) -> None:
    grades = {gold: score(Target("choice", gold, options=OPTIONS), reply).value for gold in "ABCD"}
    assert grades == {gold: float(gold == meant) for gold in "ABCD"}


def test_a_listed_answer_with_its_option_text_counts() -> None:
    assert score(Target("choice", "B", options=("one", "two", "three")), "b) two").value == 1.0
    assert score(Target("choice", "B", options=("one", "two", "three")), "b) one").value == 0.0


@pytest.mark.parametrize(("reply", "expected"), CHOICE)
def test_a_choice_answer_followed_by_its_explanation_counts_and_a_hedge_does_not(
    reply: str, expected: float
) -> None:
    assert score(Target("choice", "B", options=OPTIONS), reply).value == expected


@pytest.mark.parametrize(("gold", "reply", "expected"), LABEL)
def test_a_label_followed_by_its_explanation_counts_and_a_hedge_does_not(
    gold: str, reply: str, expected: float
) -> None:
    assert score(Target("label", gold, options=SENTIMENT), reply).value == expected
