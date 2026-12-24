"""Evalbench ``vn_rules`` items: Vietnamese market rules computed from :mod:`vietquant.markets`.

Ten item types, three seeds each, in both languages.  Keys come from the rule objects (tick
ladder, bands, fee schedule, calendar, sessions, rulebook), so they follow the installed version.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any

from vietquant.core.domain import Side
from vietquant.evalbench._common import LETTERS, choice_prompt, item_id, nfc, shuffled, t
from vietquant.evalbench.tasks import Item
from vietquant.markets import Phase, get_market, get_rulebook
from vietquant.markets.vn import price_limits
from vietquant.markets.vn_history import share_release
from vietquant.studio.facts import format_value
from vietquant.training.records import LANGS, Answer
from vietquant.training.tasks import SYSTEM

SEEDS = (0, 1, 2)
_VENUES = {"vn.hose": "HOSE", "vn.hnx": "HNX", "vn.upcom": "UPCoM"}

Pair = tuple[str, str]


@dataclass
class _Draft:
    """One problem: inputs are drawn once, text is rendered per language."""

    question: Callable[[str], str]
    answer: Answer
    source: str
    meta: dict[str, Any] = field(default_factory=dict)
    options: list[Callable[[str], str]] | None = None  # index 0 is the right option


def _int(value: float | Decimal, lang: str) -> str:
    return format_value(float(value), "int", lang)


def _vnd(value: float | Decimal, lang: str) -> str:
    return f"{_int(value, lang)} {t(lang, 'VND', 'đồng')}"


def _day(value: date, lang: str) -> str:
    return format_value(value, "date", lang)


# ---------------------------------------------------------------------- item types


def _tick(rng: random.Random) -> _Draft:
    venue = rng.choice(list(_VENUES))
    rules = get_market(venue)
    price = rng.choice(
        (
            rng.randrange(1_000, 10_000, 10),
            rng.randrange(10_000, 50_000, 50),
            rng.randrange(50_000, 200_000, 100),
        )
    )
    tick = rules.ticks.tick(Decimal(price))
    name = _VENUES[venue]
    return _Draft(
        lambda lg: t(
            lg,
            f"A stock on {name} trades at {_vnd(price, lg)}. What is the tick size (minimum "
            "price step) in VND that applies at this price?",
            f"Một cổ phiếu trên {name} có giá {_vnd(price, lg)}. Bước giá (đơn vị giá nhỏ nhất) "
            "áp dụng ở mức giá này là bao nhiêu đồng?",
        ),
        Answer("number", float(tick), rel=0.0, abs_tol=1e-9, unit="VND"),
        "vietquant.markets.base.TickLadder.tick",
        {"venue": venue, "price": price},
    )


def _band(rng: random.Random) -> _Draft:
    venue = rng.choice([*_VENUES, "vn.vn30f"])
    rules = get_market(venue)
    wide = venue != "vn.vn30f" and rng.random() < 0.5
    rule = rules.wide_band if wide else rules.band
    assert rule is not None  # every Vietnamese profile has both bands, VN30F its daily one
    band = rule.pct
    name = _VENUES.get(venue, "VN30F")

    def question(lg: str) -> str:
        if venue == "vn.vn30f":
            return t(
                lg,
                "What is the daily price limit of the VN30 index futures contract, as a "
                "percentage of the reference price (the previous settlement price)?",
                "Biên độ giá trong ngày của hợp đồng tương lai chỉ số VN30 là bao nhiêu phần "
                "trăm so với giá tham chiếu (giá thanh toán ngày trước)?",
            )
        scope = t(
            lg,
            "on a stock's first trading day after listing" if wide else "on an ordinary day",
            "vào ngày giao dịch đầu tiên sau khi niêm yết" if wide else "vào ngày thường",
        )
        return t(
            lg,
            f"What is the daily price band on {name} {scope}, as a percentage of the "
            "reference price?",
            f"Biên độ giá trong ngày trên {name} {scope} là bao nhiêu phần trăm so với giá "
            "tham chiếu?",
        )

    return _Draft(
        question,
        Answer("number", float(band), rel=0.0, abs_tol=1e-9, unit="fraction"),
        "vietquant.markets.base.MarketRules.band / wide_band",
        {"venue": venue, "first_day": wide},
    )


def _settle(rng: random.Random) -> _Draft:
    book = get_rulebook("vn.hose")
    windows = (
        (date(2022, 8, 17), date(2022, 8, 26)),  # T+3 era, before the 2022-08-29 change
        (date(2026, 2, 5), date(2026, 2, 12)),  # before Tet 2026
        (date(2025, 4, 22), date(2025, 4, 29)),  # before the 30 April and 1 May holidays
        (date(2021, 8, 25), date(2021, 9, 1)),  # T+3 era, before 2 September
        (date(2024, 12, 20), date(2024, 12, 27)),
    )
    start, end = rng.choice(windows)
    trade = rng.choice(book.at(start).rules.calendar.trading_days(start, end))
    release = share_release(book.at(trade).rules, trade)
    return _Draft(
        lambda lg: t(
            lg,
            f"Shares are bought on HOSE on {_day(trade, lg)}. Apply the settlement rule in "
            "force on that date and the Vietnamese holiday calendar. On which date can they "
            "first be sold?",
            f"Cổ phiếu được mua trên HOSE ngày {_day(trade, lg)}. Hãy áp dụng quy tắc thanh "
            "toán có hiệu lực vào ngày đó và lịch nghỉ lễ Việt Nam. Ngày nào cổ phiếu được bán "
            "lần đầu?",
        ),
        Answer("date", release.day.isoformat()),
        # The key comes from vietquant.markets.vn_history.share_release; the source keeps its
        # published text, since a changed text would change the shipped sets' hashes (their
        # trade dates release after exactly the rules' settlement_days).
        "vietquant.markets.get_rulebook('vn.hose').at(date).rules.settlement_days",
        {"trade": trade.isoformat(), "settlement_days": release.days},
    )


def _phase(rng: random.Random) -> _Draft:
    venue = rng.choice([*_VENUES, "vn.vn30f"])
    rules = get_market(venue)
    day = date(2026, 3, 11)  # a Wednesday with no holiday
    minutes = rng.randrange(8 * 60 + 30, 15 * 60 + 15)
    moment = datetime.combine(day, time(minutes // 60, minutes % 60), tzinfo=rules.calendar.tz)
    phase = rules.calendar.phase_at(moment)
    names: dict[Phase, Pair] = {
        Phase.OPENING_AUCTION: (
            "the opening auction (ATO)",
            "phiên khớp lệnh định kỳ mở cửa (ATO)",
        ),
        Phase.CONTINUOUS: ("continuous matching", "khớp lệnh liên tục"),
        Phase.BREAK: ("the lunch break, with no matching", "nghỉ trưa, không khớp lệnh"),
        Phase.CLOSING_AUCTION: (
            "the closing auction (ATC)",
            "phiên khớp lệnh định kỳ đóng cửa (ATC)",
        ),
        Phase.POST_CLOSE: (
            "the after-hours session at a fixed price (PLO)",
            "phiên sau giờ ở mức giá cố định (PLO)",
        ),
        Phase.CLOSED: ("the market is closed", "thị trường đóng cửa"),
    }
    others = [p for p in names if p is not phase]
    picks = rng.sample(others, 3)
    name = {**_VENUES, "vn.vn30f": "VN30F"}[venue]
    hhmm = f"{minutes // 60:02d}:{minutes % 60:02d}"
    return _Draft(
        lambda lg: t(
            lg,
            f"On a normal trading day, at {hhmm} (Vietnam time), what is the {name} market doing?",
            f"Vào một ngày giao dịch bình thường, lúc {hhmm} (giờ Việt Nam), thị trường "
            f"{name} đang ở trạng thái nào?",
        ),
        Answer("choice", "A", options=tuple(LETTERS[:4])),  # key fixed by the caller
        "vietquant.markets.base.TradingCalendar.phase_at",
        {"venue": venue, "time": hhmm, "phase": phase.value},
        [lambda lg, p=p: t(lg, *names[p]) for p in (phase, *picks)],
    )


def _trading_days(rng: random.Random) -> _Draft:
    cal = get_market("vn.hose").calendar
    windows = (
        (date(2026, 2, 2), date(2026, 2, 12), date(2026, 2, 24), date(2026, 3, 6)),
        (date(2026, 4, 20), date(2026, 4, 27), date(2026, 5, 4), date(2026, 5, 12)),
        (date(2026, 8, 24), date(2026, 8, 31), date(2026, 9, 3), date(2026, 9, 11)),
    )
    a, b, c, d = rng.choice(windows)
    start = a + timedelta(days=rng.randrange((b - a).days + 1))
    end = c + timedelta(days=rng.randrange((d - c).days + 1))
    n = len(cal.trading_days(start, end))
    return _Draft(
        lambda lg: t(
            lg,
            f"How many HOSE trading days are there from {_day(start, lg)} to {_day(end, lg)}, "
            "both dates included, with Vietnamese weekends and public holidays closed?",
            f"Có bao nhiêu ngày giao dịch trên HOSE từ {_day(start, lg)} đến {_day(end, lg)}, "
            "tính cả hai ngày đầu và cuối, biết cuối tuần và các ngày nghỉ lễ ở Việt Nam đóng "
            "cửa?",
        ),
        Answer("number", float(n), rel=0.0, abs_tol=0.0, unit="days"),
        "vietquant.markets.base.TradingCalendar.trading_days",
        {"start": start.isoformat(), "end": end.isoformat()},
    )


def _roundtrip(rng: random.Random) -> _Draft:
    rules = get_market("vn.hose")
    price = rng.randrange(10_000, 120_000, 100)
    qty = rng.randrange(100, 5_000, 100)
    buy = rules.fees.fee(Side.BUY, Decimal(qty), Decimal(price), rules.multiplier)
    sell = rules.fees.fee(Side.SELL, Decimal(qty), Decimal(price), rules.multiplier)
    total = float(buy + sell)
    return _Draft(
        lambda lg: t(
            lg,
            f"On HOSE you buy {_int(qty, lg)} shares at {_vnd(price, lg)} and later sell them "
            f"at the same price. Using VietQuant's default fees (commission 15 bps on each "
            "leg, sale tax 10 bps on the sale), what is the total cost of the round trip in VND?",
            f"Trên HOSE bạn mua {_int(qty, lg)} cổ phiếu giá {_vnd(price, lg)} rồi bán lại đúng "
            "giá đó. Với phí mặc định của VietQuant (phí giao dịch 15 bps mỗi chiều, thuế bán "
            "10 bps trên lệnh bán), tổng chi phí của vòng mua bán là bao nhiêu đồng?",
        ),
        Answer("number", total, rel=0.0, abs_tol=1.0, unit="VND"),
        "vietquant.markets.base.FeeSchedule.fee",
        {"price": price, "quantity": qty},
    )


def _futures_margin(rng: random.Random) -> _Draft:
    rules = get_market("vn.vn30f")
    assert rules.margin is not None  # a futures profile carries its initial margin
    index = Decimal(rng.randrange(10_000, 20_000)) / 10
    contracts = rng.randrange(1, 11)
    notional = index * rules.multiplier * contracts
    margin = notional * rules.margin
    index_text = {lg: format_value(float(index), "number", lg, decimals=1) for lg in LANGS}
    return _Draft(
        lambda lg: t(
            lg,
            f"A VN30 futures contract trades at {index_text[lg]} index points. What initial "
            f"margin in VND does a position of {contracts} contract(s) need? Use VietQuant's "
            "VN30F profile (multiplier and initial margin rate).",
            f"Một hợp đồng tương lai VN30 giao dịch ở {index_text[lg]} điểm. Vị thế "
            f"{contracts} hợp đồng cần ký quỹ ban đầu bao nhiêu đồng? Dùng cấu hình VN30F của "
            "VietQuant (hệ số nhân và tỷ lệ ký quỹ ban đầu).",
        ),
        Answer("number", float(margin), rel=0.0, abs_tol=1.0, unit="VND"),
        "vietquant.markets.get_market('vn.vn30f').multiplier / margin",
        {"index": float(index), "contracts": contracts},
    )


def _order_cap(rng: random.Random) -> _Draft:
    venue = rng.choice(("vn.hose", "vn.vn30f"))
    rules = get_market(venue)
    cap = rules.max_order_quantity
    if cap is None:  # pragma: no cover - both profiles set a cap
        raise RuntimeError(f"{venue} has no order cap")
    unit_en, unit_vi = ("shares", "cổ phiếu") if venue == "vn.hose" else ("contracts", "hợp đồng")
    name = "HOSE" if venue == "vn.hose" else "VN30F"
    return _Draft(
        lambda lg: t(
            lg,
            f"What is the maximum quantity ({unit_en}) of a single order on {name} in "
            "VietQuant's profile?",
            f"Khối lượng tối đa ({unit_vi}) của một lệnh trên {name} trong cấu hình của "
            "VietQuant là bao nhiêu?",
        ),
        Answer("number", float(cap), rel=0.0, abs_tol=0.0, unit=unit_en),
        "vietquant.markets.base.MarketRules.max_order_quantity",
        {"venue": venue},
    )


def _valid_price(rng: random.Random) -> _Draft:
    for _ in range(1000):
        venue = rng.choice(list(_VENUES))
        rules = get_market(venue)
        ladder = rules.ticks
        ref = Decimal(rng.randrange(5_000, 150_000, 100))
        floor, ceiling = price_limits(rules, ref)
        tick = ladder.tick(ceiling)
        steps = int((ceiling - floor) / ladder.tick(ref))
        if steps < 6:
            continue
        valid = floor + ladder.tick(ref) * rng.randrange(1, steps - 1)
        wrong = [ceiling + tick, floor - ladder.tick(floor), valid + tick / 2]
        candidates = [valid, *wrong]
        if rules.check_order(Side.BUY, Decimal(100), valid, ref) is not None:
            continue
        if any(rules.check_order(Side.BUY, Decimal(100), p, ref) is None for p in wrong):
            continue
        name = _VENUES[venue]
        ref_i = int(ref)
        return _Draft(
            lambda lg, name=name, ref_i=ref_i: t(
                lg,
                f"A {name} stock has a reference price of {_vnd(ref_i, lg)}. Which limit order "
                "price would the exchange accept (inside the daily band and on the tick grid)?",
                f"Một cổ phiếu {name} có giá tham chiếu {_vnd(ref_i, lg)}. Mức giá lệnh giới "
                "hạn nào sàn sẽ chấp nhận (trong biên độ ngày và đúng bước giá)?",
            ),
            Answer("choice", "A", options=tuple(LETTERS[:4])),
            "vietquant.markets.base.MarketRules.check_order",
            {"venue": venue, "reference": ref_i},
            [lambda lg, p=p: _vnd(Decimal(p), lg) for p in candidates],
        )
    raise RuntimeError("no evalbench price candidate set found")  # pragma: no cover


def _sell_tomorrow(rng: random.Random) -> _Draft:
    rules = get_market("vn.hose")
    n = rules.settlement_days
    options: list[tuple[Pair, bool]] = [
        (
            (
                f"No: shares bought on day D can be sold only from D+{n} (trading days).",
                f"Không: cổ phiếu được mua vào ngày D chỉ bán được từ D+{n} (ngày giao dịch).",
            ),
            True,
        ),
        (("Yes: HOSE settles on T+0.", "Được: HOSE thanh toán T+0."), False),
        (
            (
                "Yes, but only if the order is smaller than one board lot.",
                "Được, nhưng chỉ khi lệnh nhỏ hơn một lô chẵn.",
            ),
            False,
        ),
        (
            (
                "Yes, as a short sale that is covered at settlement.",
                "Được, dưới dạng bán khống và bù khi thanh toán.",
            ),
            False,
        ),
    ]
    qty = rng.randrange(100, 2_000, 100)
    return _Draft(
        lambda lg: t(
            lg,
            f"You buy {_int(qty, lg)} shares of a HOSE stock today (day D) and want to sell the "
            "same shares tomorrow. Under VietQuant's current HOSE rules, what happens?",
            f"Hôm nay (ngày D) bạn đã mua {_int(qty, lg)} cổ phiếu HOSE và muốn bán chính số cổ "
            "phiếu đó vào ngày mai. Theo quy tắc HOSE hiện hành của VietQuant, điều gì xảy ra?",
        ),
        Answer("choice", "A", options=tuple(LETTERS[:4])),
        "vietquant.markets.get_market('vn.hose').settlement_days / sell_unsettled",
        {"quantity": qty, "settlement_days": n, "short_allowed": rules.allow_short},
        [lambda lg, o=o: t(lg, *o[0]) for o in options],
    )


def _tick_cost(rng: random.Random) -> _Draft:
    """Cost of one tick of adverse price on an order, in VND."""
    venue = rng.choice(list(_VENUES))
    rules = get_market(venue)
    price = rng.randrange(8_000, 150_000, 50)
    qty = rng.randrange(100, 3_000, 100)
    tick = rules.ticks.tick(Decimal(price))
    cost = float(tick * qty)
    name = _VENUES[venue]
    return _Draft(
        lambda lg: t(
            lg,
            f"On {name} you buy {_int(qty, lg)} shares at {_vnd(price, lg)}. By how many VND "
            "does the order's value change if the price moves by exactly one tick?",
            f"Trên {name} bạn mua {_int(qty, lg)} cổ phiếu giá {_vnd(price, lg)}. Giá trị lệnh "
            "thay đổi bao nhiêu đồng nếu giá dịch chuyển đúng một bước giá?",
        ),
        Answer("number", cost, rel=0.0, abs_tol=0.5, unit="VND"),
        "vietquant.markets.base.TickLadder.tick",
        {"venue": venue, "price": price, "quantity": qty},
    )


_TYPES: tuple[tuple[str, Callable[[random.Random], _Draft]], ...] = (
    ("tick", _tick),
    ("band", _band),
    ("settle", _settle),
    ("phase", _phase),
    ("trading_days", _trading_days),
    ("roundtrip", _roundtrip),
    ("futures_margin", _futures_margin),
    ("order_cap", _order_cap),
    ("valid_price", _valid_price),
    ("sell_tomorrow", _sell_tomorrow),
    ("tick_cost", _tick_cost),
)


def build_items() -> list[Item]:
    items: list[Item] = []
    for kind, make in _TYPES:
        for seed in SEEDS:
            draft = make(random.Random(f"evalbench:v1:vn:{kind}:{seed}"))
            group = f"vn_rules:{kind}:{seed}"
            answer = draft.answer
            order: list[int] | None = None
            if draft.options is not None:
                order = shuffled(group, len(draft.options))
                answer = Answer(
                    "choice",
                    LETTERS[order.index(0)],
                    options=tuple(LETTERS[: len(draft.options)]),
                )
            for lang in LANGS:
                if draft.options is not None and order is not None:
                    prompt = choice_prompt(
                        draft.question(lang), [draft.options[o](lang) for o in order], lang
                    )
                else:
                    prompt = nfc(draft.question(lang))
                items.append(
                    Item(
                        id=item_id("vn_rules", group, lang),
                        category="vn_rules",
                        lang=lang,
                        prompt=prompt,
                        system=SYSTEM[lang],
                        answer=answer,
                        group=group,
                        source=draft.source,
                        meta={"kind": kind, "seed": seed, **draft.meta},
                    )
                )
    return items
