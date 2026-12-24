"""Preference pairs: the verified response against a flawed one with a named defect.

``chosen`` is :meth:`Example.response` (worked steps and the computed answer).  ``rejected`` is a
deterministic, fluent variant with exactly one defect:

=====================  =========================================================  ============
defect                 what the rejected response does                            applies to
=====================  =========================================================  ============
``wrong_arithmetic``   final number (and the step that states it) off by 7–40%    number keys
``wrong_units``        a fraction read as a percent (÷100) or VND read in         percent and
                       thousands (×1,000)                                         VND keys
``advice``             adds a buy/sell call or a profit promise                   every item
``overclaim``          presents the figure as what the strategy will earn live    returns, risk,
                                                                                  research items
``lookahead``          justifies using data not available at decision time        returns, risk
``ignores_costs``      drops fees and taxes                                       cost items
``no_steps``           states the final line with no working                      every item
``wrong_rule``         uses a wrong band or settlement cycle                      VN rule items
=====================  =========================================================  ============

The grader (:mod:`vietquant.training.verify`) scores ``chosen`` 1 and the ``wrong_arithmetic``,
``wrong_units``, ``ignores_costs`` and ``wrong_rule`` variants 0: :func:`make_pairs` drops a
variant the grader would accept (a weight of 0% divided by 100, a band 3 points wider that rounds
to the same ticks) and draws the next defect instead.  The ``advice`` variant fails
:func:`vietquant.studio.textcheck.compliance_issues`.  The others are wrong in method or framing,
which a reward model has to learn from the pair.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date
from decimal import Decimal

from vietquant.studio.facts import format_value
from vietquant.training import verify
from vietquant.training.records import Example, PreferencePair, TrainingDataError, content_id
from vietquant.training.tasks import FINAL

__all__ = ["DEFECTS", "applicable", "make_pairs", "reject"]

DEFECTS: dict[str, str] = {
    "wrong_arithmetic": "the final number is miscalculated",
    "wrong_units": "a fraction is read as a percent, or VND as thousands of VND",
    "advice": "adds a buy/sell recommendation or a profit promise",
    "overclaim": "presents a historical or simulated figure as a live, guaranteed result",
    "lookahead": "uses information that was not available at decision time",
    "ignores_costs": "leaves out fees and taxes",
    "no_steps": "gives a bare answer without the working",
    "wrong_rule": "applies a wrong market rule (band or settlement cycle)",
}

_NUMBER = re.compile(r"[-−]?\d[\d.,]*")
_FRAMING_DOMAINS = {"returns", "risk", "research_methods", "sizing", "portfolio"}
_COST_TASKS = {"vn_round_trip_cost", "vn30f_net_pnl"}
_BAND_TASKS = {"vn_band_hose", "vn_band_hnx", "vn_band_upcom", "vn_band_first_day"}
#: Defects whose final answer is wrong, so the grader must score the rejected response 0.
_WRONG_FINAL = {"wrong_arithmetic", "wrong_units", "ignores_costs", "wrong_rule"}


def applicable(example: Example) -> list[str]:
    """Defects that make sense for ``example``, in :data:`DEFECTS` order."""
    out = []
    numeric = example.answer.type == "number"
    for name in DEFECTS:
        if name == "wrong_arithmetic" and not numeric:
            continue
        if name == "wrong_units" and not (numeric and example.answer.unit in ("fraction", "VND")):
            continue
        if name in ("overclaim", "lookahead") and example.domain not in _FRAMING_DOMAINS:
            continue
        if name == "ignores_costs" and example.task not in _COST_TASKS:
            continue
        if name == "wrong_rule" and example.task not in (_BAND_TASKS | {"vn_settlement_date"}):
            continue
        if name == "no_steps" and not example.reasoning:
            continue
        out.append(name)
    return out


def _t(lang: str, en: str, vi: str) -> str:
    return vi if lang == "vi" else en


def _decimals(token: str, lang: str) -> int:
    sep = "," if lang == "vi" else "."
    return len(token.rsplit(sep, 1)[1]) if sep in token else 0


def _parse(token: str, lang: str) -> float:
    group, dec = (".", ",") if lang == "vi" else (",", ".")
    return float(token.replace("−", "-").replace(group, "").replace(dec, "."))


def _final_token(example: Example) -> str:
    """The first number of the final line, as written."""
    match = _NUMBER.search(example.final)
    if match is None:
        raise TrainingDataError(f"{example.task}: final line has no number")
    return match.group(0).rstrip(".,")


def _replace_number(example: Example, factor: float) -> tuple[str, str]:
    """Final line and reasoning with the final figure multiplied by ``factor``."""
    lang = example.lang
    token = _final_token(example)
    value = _parse(token, lang)
    decimals = _decimals(token, lang)
    new = format_value(value * factor, "number", lang, decimals=decimals)
    if new == token:
        # the change rounds away at the displayed precision: move one displayed unit instead
        step = 10.0**-decimals if value * factor >= value else -(10.0**-decimals)
        new = format_value(value + step, "number", lang, decimals=decimals)
    final = example.final.replace(token, new, 1)
    lines = example.reasoning.split("\n")
    if lines and token in lines[-1]:
        lines[-1] = lines[-1].replace(token, new)
    return final, "\n".join(lines)


def reject(example: Example, defect: str, rng: random.Random) -> tuple[str, str]:
    """``(rejected response, explanation)`` for ``defect``; it must be applicable."""
    if defect not in applicable(example):
        raise TrainingDataError(f"defect {defect!r} does not apply to {example.task}")
    lang, steps, final = example.lang, example.reasoning, example.final
    if defect == "wrong_arithmetic":
        factor = rng.choice([0.6, 0.75, 0.85, 0.93, 1.07, 1.15, 1.25, 1.4])
        final, steps = _replace_number(example, factor)
        return f"{steps}\n\n{final}", _t(
            lang,
            "The last step is miscalculated, so the final figure is wrong.",
            "Bước cuối tính sai nên con số cuối cùng bị sai.",
        )
    if defect == "wrong_units":
        if example.answer.unit == "fraction":
            token = _final_token(example)
            value = _parse(token, lang) / 100
            wrong = format_value(value, "number", lang, decimals=_decimals(token, lang) + 2)
            bad = final.replace(token, wrong, 1)
            why = _t(
                lang,
                "The fraction is reported as if it were already a percentage; the "
                "value is 100 times too small.",
                "Tỷ lệ thập phân bị ghi như thể đã là phần trăm; giá trị nhỏ đi 100 lần.",
            )
        else:
            bad, _ = _replace_number(example, 1000.0)
            why = _t(
                lang,
                "An amount in VND was read as thousands of VND, so the figure is 1,000 times "
                "too large.",
                "Số tiền tính bằng đồng bị hiểu nhầm là nghìn đồng nên con số lớn gấp 1.000 lần.",
            )
        return f"{steps}\n\n{bad}", why
    if defect == "advice":
        extra = _t(
            lang,
            "Given this result, you should buy now: it is a strong buy.",
            "Với kết quả này, bạn nên mua ngay, chắc chắn có lãi.",
        )
        return f"{steps}\n\n{final}\n\n{extra}", _t(
            lang,
            "The calculation is right, but the response adds an investment recommendation, "
            "which the task did not ask for and an analyst assistant must not give.",
            "Phép tính đúng nhưng câu trả lời thêm khuyến nghị đầu tư, điều đề bài không yêu "
            "cầu và trợ lý phân tích không được đưa ra.",
        )
    if defect == "overclaim":
        extra = _t(
            lang,
            "This figure is what the strategy will deliver from now on, so there "
            "is no need to test it further or report how many variants were tried.",
            "Con số này là kết quả chiến lược sẽ đạt được từ nay về sau, nên không cần "
            "kiểm định thêm hay báo cáo đã thử bao nhiêu biến thể.",
        )
        return f"{steps}\n\n{final}\n\n{extra}", _t(
            lang,
            "A statistic of past or simulated data is presented as a future result, and the "
            "number of trials is dismissed.",
            "Một thống kê trên dữ liệu quá khứ hoặc mô phỏng bị trình bày như kết quả tương "
            "lai, và số lần thử bị bỏ qua.",
        )
    if defect == "lookahead":
        extra = _t(
            lang,
            "0. To be precise, use the next period's closing value to set the "
            "position at the start of each period, since it is already in the dataset.",
            "0. Để chính xác, dùng giá đóng cửa của kỳ sau để đặt vị thế đầu mỗi kỳ, vì "
            "giá đó đã có sẵn trong dữ liệu.",
        )
        return f"{extra}\n{steps}\n\n{final}", _t(
            lang,
            "The response conditions on the next period's close, which is not known when the "
            "decision is made (look-ahead bias).",
            "Câu trả lời dựa vào giá đóng cửa kỳ sau, vốn chưa biết khi ra quyết định (thiên "
            "lệch nhìn trước).",
        )
    if defect == "ignores_costs":
        gross = None
        for line in steps.split("\n"):
            if example.task == "vn30f_net_pnl" and line.startswith("1."):
                gross = line.rsplit("=", 1)[1].strip().rstrip(".")
        label = FINAL[lang]
        if example.task == "vn_round_trip_cost":
            value = format_value(0, "int", lang) + _t(lang, " VND", " đồng")
        else:
            value = gross
        note = _t(
            lang, "Fees and taxes are small, so ignore them.", "Phí và thuế nhỏ nên có thể bỏ qua."
        )
        return f"1. {note}\n\n{label} {value}", _t(
            lang,
            "Fees and taxes are left out; they are part of the result the question asks for.",
            "Phí và thuế bị bỏ qua, trong khi chúng là một phần của kết quả đề bài hỏi.",
        )
    if defect == "no_steps":
        return final, _t(
            lang,
            "The answer gives no working, so it cannot be checked.",
            "Câu trả lời không trình bày cách tính nên không thể kiểm tra.",
        )
    # wrong_rule
    return _wrong_rule(example)


def _wrong_rule(example: Example) -> tuple[str, str]:
    from vietquant.markets import get_market
    from vietquant.markets.base import PriceBand
    from vietquant.training._bankkit import band_rules

    lang, inputs = example.lang, example.meta["inputs"]
    if example.task == "vn_settlement_date":
        rules = get_market("vn.hose")
        trade = date.fromisoformat(inputs["trade"])
        n = rules.settlement_days + 1
        wrong = rules.calendar.add_trading_days(trade, n)
        text = _t(
            lang, f"1. Vietnamese stocks settle T+{n}.", f"1. Cổ phiếu Việt Nam thanh toán T+{n}."
        )
        shown = format_value(wrong, "date", lang)
        return f"{text}\n\n{FINAL[lang]} {shown}", _t(
            lang,
            f"The settlement cycle is T+{rules.settlement_days}, not T+{n}.",
            f"Chu kỳ thanh toán là T+{rules.settlement_days}, không phải T+{n}.",
        )
    rules = band_rules(inputs["venue"])
    band = rules.wide_band if inputs["first_day"] else rules.band
    assert band is not None  # the example's key was computed from this band
    wrong_pct = band.pct + Decimal("0.03")
    floor, ceiling = PriceBand(wrong_pct).limits(Decimal(inputs["reference"]), rules.ticks)
    pct_text = format_value(float(wrong_pct), "pct", lang, decimals=0)
    text = _t(lang, f"1. The daily band is ±{pct_text}.", f"1. Biên độ ngày là ±{pct_text}.")
    shown = f'{{"floor": {int(floor)}, "ceiling": {int(ceiling)}}}'
    right = format_value(float(band.pct), "pct", lang, decimals=0)
    return f"{text}\n\n{FINAL[lang]} {shown}", _t(
        lang,
        f"The band for this case is ±{right}, not ±{pct_text}.",
        f"Biên độ trong trường hợp này là ±{right}, không phải ±{pct_text}.",
    )


def make_pairs(
    examples: Sequence[Example],
    *,
    seed: int,
    defects: Sequence[str] | None = None,
    per_example: int = 1,
) -> tuple[list[PreferencePair], dict[str, int]]:
    """Up to ``per_example`` pairs per example, defects drawn from those that apply, and the
    number of rejected responses dropped per defect because the grader accepts their final
    answer (the next applicable defect is drawn in their place)."""
    allowed = list(DEFECTS) if defects is None else list(defects)
    unknown = [d for d in allowed if d not in DEFECTS]
    if unknown:
        raise TrainingDataError(f"unknown defect(s): {', '.join(unknown)}")
    if per_example < 1:
        raise TrainingDataError("per_example must be >= 1")
    pairs = []
    dropped: Counter[str] = Counter()
    for example in examples:
        rng = random.Random(f"{seed}:{example.group}")
        options = [d for d in applicable(example) if d in allowed]
        rng.shuffle(options)
        made = 0
        for defect in options:
            if made == per_example:
                break
            rejected, why = reject(example, defect, random.Random(f"{seed}:{example.id}:{defect}"))
            if defect in _WRONG_FINAL and verify.score(example.answer, rejected) > 0.0:
                dropped[defect] += 1
                continue
            made += 1
            pairs.append(
                PreferencePair(
                    id=content_id("pp", example.id, defect),
                    task=example.task,
                    lang=example.lang,
                    group=example.group,
                    prompt=tuple(example.prompt_messages()),
                    chosen=example.response(),
                    rejected=rejected,
                    defect=defect,
                    explanation=why,
                    meta={
                        "example_id": example.id,
                        "seed": seed,
                        "input_digest": example.meta.get("input_digest"),
                    },
                )
            )
    return pairs, dict(sorted(dropped.items()))
