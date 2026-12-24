"""Which venue rules a question asks about, and the words that state them.

Every rule answer gives the lot size, settlement, price band and short selling; a question about
ticks, hours, fees, margin, order types, the contract multiplier or the order cap gets that rule
first (:func:`topics`, :func:`state`, :func:`phrase`).  The values are read from a
:class:`~vietquant.markets.base.MarketRules`, so they are those of the date asked.
"""

from __future__ import annotations

import re
from datetime import time
from decimal import Decimal

from vietquant.markets import list_markets
from vietquant.markets.base import MarketRules
from vietquant.studio.facts import format_value

__all__ = ["PHASE_NAMES", "TOPICS", "label", "lot", "market_named", "phrase", "state", "topics"]

PHASE_NAMES = {
    "en": {
        "pre_open": "pre-open",
        "opening_auction": "opening auction",
        "continuous": "continuous trading",
        "break": "break",
        "closing_auction": "closing auction",
        "post_close": "post-close",
        "closed": "closed",
    },
    "vi": {
        "pre_open": "trước giờ mở cửa",
        "opening_auction": "khớp lệnh định kỳ mở cửa",
        "continuous": "khớp lệnh liên tục",
        "break": "nghỉ giữa phiên",
        "closing_auction": "khớp lệnh định kỳ đóng cửa",
        "post_close": "giao dịch sau giờ",
        "closed": "đóng cửa",
    },
}

#: topic -> (pattern on folded text, the ``MarketRules`` field it reads, Vietnamese, English)
TOPICS = {
    "ticks": (r"\bticks?\b|buoc gia|don vi yet gia", "ticks", "Bước giá", "Tick size"),
    "hours": (
        r"\b(?:trading|opening|market) hours?|\bsessions?\b|gio giao dich|khung gio|may gio|"
        r"phien (?:giao dich|sang|chieu|ato|atc)|mo cua|dong cua|\b(?:open|close)s? at\b|what time",
        "calendar", "Giờ giao dịch", "Trading hours",
    ),
    "fees": (
        r"\bfees?\b|\btax(?:es)?\b|commission|\bphi (?:giao dich|mua|ban|moi)|\bthue\b|hoa hong|"
        r"\bphi (?:va|cua|tren)\b",
        "fees", "Phí và thuế", "Fees and taxes",
    ),
    "margin": (r"\bmargins?\b|ky quy", "margin", "Ký quỹ ban đầu", "Initial margin"),
    "orders": (r"\border types?|loai lenh|cac lenh", "order_types", "Loại lệnh", "Order types"),
    "multiplier": (
        r"multiplier|contract size|he so nhan|do lon hop dong", "multiplier",
        "Hệ số nhân", "Contract multiplier",
    ),
    "cap": (
        r"(?:max(?:imum)?|largest) order|order (?:size )?cap|khoi luong toi da|toi da moi lenh",
        "max_order_quantity", "Khối lượng tối đa mỗi lệnh", "Largest order",
    ),
}  # fmt: skip


_NAMED = (
    (r"\betf\b|chung chi quy", "vn.hose.etf"),
    (r"\bhose\b|ho chi minh stock|\bhsx\b", "vn.hose"),
    (r"\bhnx\b|hanoi stock", "vn.hnx"),
    (r"\bupcom\b", "vn.upcom"),
    (r"\bvn30f\b|phai sinh|vn30 futures|futures vn", "vn.vn30f"),
    (r"\bcme\b|\bcbot\b|\bnymex\b|\bcomex\b", "futures.cme"),
    (r"perpetual|\bperps?\b|vinh cuu", "crypto.perp"),
    (r"\bcrypto\b|bitcoin|tien (?:ma hoa|so)|tien dien tu", "crypto.spot"),
    (r"\bforex\b|\bfx\b|ngoai hoi|ngoai te", "fx.spot"),
    (r"\bus (?:equity|equities|stocks?)\b|\bnyse\b|\bnasdaq\b|co phieu my\b", "us.equity"),
)


def market_named(folded: str) -> str | None:
    """The venue profile a folded rule question names, by id or by name."""
    for market in list_markets():
        if re.search(rf"(?<![\w.]){re.escape(market)}(?!\w|\.\w)", folded):
            return market
    return next((market for pattern, market in _NAMED if re.search(pattern, folded)), None)


def topics(folded: str) -> list[str]:
    """The topics a folded question names, in the order of :data:`TOPICS`."""
    return [topic for topic, (pattern, *_) in TOPICS.items() if re.search(pattern, folded)]


def label(topic: str, lang: str) -> str:
    return TOPICS[topic][2 if lang == "vi" else 3]


def _num(value: Decimal, lang: str) -> str:
    exponent = value.normalize().as_tuple().exponent
    decimals = max(0, -exponent) if isinstance(exponent, int) else 0
    return format_value(float(value), "number", lang, decimals=decimals)


def _ticks(rules: MarketRules, vi: bool, lang: str) -> str:
    # the price of a derivative is in points, not in money
    unit = (" điểm" if vi else " points") if rules.multiplier != 1 else f" {rules.currency}"
    steps = [(start, f"{_num(step, lang)}{unit}") for start, step in rules.ticks.steps]
    if len(steps) == 1:
        return steps[0][1]
    first = f"{steps[0][1]} {'dưới' if vi else 'below'} {_num(steps[1][0], lang)}{unit}"
    rest = [
        f"{step} {'từ' if vi else 'from'} {_num(start, lang)}{unit}" for start, step in steps[1:]
    ]
    return ", ".join([first, *rest])


def _hours(rules: MarketRules, vi: bool, lang: str) -> str:
    regular = [s for s in rules.calendar.regular if s.phase.value not in ("break", "closed")]
    if not regular:
        return "giao dịch cả ngày lẫn đêm" if vi else "trading around the clock"

    def clock(value: time) -> str:
        return "24:00" if value >= time(23, 59) else value.strftime("%H:%M")

    spans: dict[str, list[list[str]]] = {}
    for s in regular:
        same = spans.setdefault(s.phase.value, [])
        if same and same[-1][1] == clock(s.start):  # two parts of one stretch of the clock
            same[-1][1] = clock(s.end)
        else:
            same.append([clock(s.start), clock(s.end)])
    joint = " và " if vi else " and "
    parts = [
        f"{PHASE_NAMES[lang][phase]} {joint.join('–'.join(span) for span in same)}"
        for phase, same in spans.items()
    ]
    zone = f"múi giờ {rules.calendar.tz}" if vi else f"{rules.calendar.tz} time"
    return f"{', '.join(parts)} ({zone})"


def _fees(rules: MarketRules, vi: bool, lang: str) -> str:
    fees = rules.fees
    parts = [
        f"hoa hồng {_num(fees.commission_bps, lang)} bps (mỗi công ty chứng khoán một khác)"
        if vi
        else f"commission {_num(fees.commission_bps, lang)} bps (brokers differ)"
    ]
    tax = _num(fees.sell_tax_bps, lang)
    parts.append(f"thuế khi bán {tax} bps" if vi else f"sell tax {tax} bps")
    if fees.per_contract:
        each = f"{_num(fees.per_contract, lang)} {rules.currency}"
        parts.append(f"{each} mỗi hợp đồng" if vi else f"{each} per contract")
    return ", ".join(parts)


_LOT_UNITS = {
    "vn.hose": "cổ phiếu", "vn.hnx": "cổ phiếu", "vn.upcom": "cổ phiếu", "us.equity": "cổ phiếu",
    "vn.hose.etf": "chứng chỉ quỹ",
    "vn.vn30f": "hợp đồng", "futures.cme": "hợp đồng", "crypto.perp": "hợp đồng",
}  # fmt: skip


def lot(rules: MarketRules, lang: str) -> str:
    """The lot size, in Vietnamese with what it counts."""
    unit = _LOT_UNITS.get(rules.id, "") if lang == "vi" else ""
    return f"{_num(rules.lot_size, lang)} {unit}".rstrip()


def phrase(topic: str, rules: MarketRules, lang: str) -> str:
    """The rule as part of a sentence; hours and fees name themselves."""
    text = state(topic, rules, lang)
    return text if topic in ("hours", "fees") else f"{label(topic, lang).lower()} {text}"


def state(topic: str, rules: MarketRules, lang: str) -> str:
    """The rule in words, without its label."""
    vi = lang == "vi"
    none = "không có trong hồ sơ" if vi else "not recorded"
    if topic == "ticks":
        return _ticks(rules, vi, lang)
    if topic == "hours":
        return _hours(rules, vi, lang)
    if topic == "fees":
        return _fees(rules, vi, lang)
    if topic == "margin":
        return none if rules.margin is None else f"{_num(rules.margin * 100, lang)}%"
    if topic == "orders":
        return ", ".join(rules.order_types) or none
    if topic == "multiplier":
        return _num(rules.multiplier, lang)
    if topic == "cap":
        cap = rules.max_order_quantity
        return none if cap is None else _num(cap, lang)
    raise ValueError(f"unknown rule topic {topic!r}")
