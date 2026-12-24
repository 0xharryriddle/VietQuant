"""Exercise bank: Vietnamese market rules read from :mod:`vietquant.markets` (private)."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from vietquant.core.domain import Side
from vietquant.markets import get_market
from vietquant.markets.vn import price_limits, vn30f_expiry
from vietquant.training._bankkit import (
    HNX_LAST_SESSION,
    band_rules,
    day,
    num,
    number_key,
    pct,
    t,
    vnd,
    whole,
)
from vietquant.training.records import Answer
from vietquant.training.tasks import Draft, register

_VENUES = {"vn.hose": "HOSE", "vn.hnx": "HNX", "vn.upcom": "UPCoM"}


def _band_draft(rng, venue: str, first_day: bool) -> Draft:
    dated = venue == "vn.hnx"
    rules = band_rules(venue)
    ref = rng.randrange(1_000, 200_000, 100 if venue != "vn.hose" else 50)
    floor, ceiling = price_limits(rules, Decimal(ref), first_day=first_day)
    rule = rules.wide_band if first_day else rules.band
    assert rule is not None  # price_limits refuses a profile without the band
    band = rule.pct
    name = _VENUES[venue]
    raw_c, raw_f = Decimal(ref) * (1 + band), Decimal(ref) * (1 - band)
    key = {"floor": int(floor), "ceiling": int(ceiling)}

    def ctx(L):
        if not first_day:
            return ""
        return t(
            L,
            " It is the stock's first trading day after listing.",
            " Đây là ngày giao dịch đầu tiên của cổ phiếu sau khi niêm yết.",
        )

    def when(L):
        if not dated:
            return ""
        return t(
            L,
            f" on {day(HNX_LAST_SESSION, L)}, the last HNX session",
            f" ngày {day(HNX_LAST_SESSION, L)}, phiên giao dịch cuối cùng của HNX",
        )

    named_day = dated or first_day  # else the question asks about today
    inputs = {"venue": venue, "reference": ref, "first_day": first_day}
    if dated:
        inputs["date"] = HNX_LAST_SESSION.isoformat()
    return Draft(
        inputs,
        "vietquant.markets.vn.price_limits",
        Answer("json", key, rel=0.0, abs_tol=0.5, unit="VND"),
        lambda L: [
            t(
                L,
                f"A {name} stock has a reference price of {vnd(ref, L)}{when(L)}.{ctx(L)} What "
                f"are the floor and ceiling prices {'that day' if named_day else 'today'}? "
                'Answer as JSON {"floor", "ceiling"} in VND.',
                f"Một cổ phiếu trên {name} có giá tham chiếu {vnd(ref, L)}{when(L)}.{ctx(L)} Giá "
                f"sàn và giá trần {'hôm đó' if named_day else 'hôm nay'} là bao nhiêu? Trả lời "
                'dạng JSON {"floor", "ceiling"} theo đồng.',
            ),
            t(
                L,
                f"Reference price {vnd(ref, L)} on {name}{when(L)}.{ctx(L)} Compute the daily "
                "price limits after tick rounding (JSON with floor and ceiling).",
                f"Giá tham chiếu {vnd(ref, L)} trên sàn {name}{when(L)}.{ctx(L)} Tính giá trần, "
                "giá sàn sau khi làm tròn theo bước giá (JSON gồm floor và ceiling).",
            ),
        ],
        lambda L: [
            t(
                L,
                f"{name} band: ±{pct(float(band), L, 0)} of the reference.",
                f"Biên độ {name}: ±{pct(float(band), L, 0)} so với giá tham chiếu.",
            ),
            t(
                L,
                f"Raw ceiling {num(float(raw_c), L, 1)}, rounded down to the tick "
                f"{whole(float(rules.ticks.tick(raw_c)), L)}: {vnd(int(ceiling), L)}.",
                f"Trần thô {num(float(raw_c), L, 1)}, làm tròn xuống theo bước giá "
                f"{whole(float(rules.ticks.tick(raw_c)), L)}: {vnd(int(ceiling), L)}.",
            ),
            t(
                L,
                f"Raw floor {num(float(raw_f), L, 1)}, rounded up to the tick "
                f"{whole(float(rules.ticks.tick(raw_f)), L)}: {vnd(int(floor), L)}.",
                f"Sàn thô {num(float(raw_f), L, 1)}, làm tròn lên theo bước giá "
                f"{whole(float(rules.ticks.tick(raw_f)), L)}: {vnd(int(floor), L)}.",
            ),
        ],
        lambda L: f'{{"floor": {int(floor)}, "ceiling": {int(ceiling)}}}',
    )


@register("vn_band_hose", "vn_market", 1, "HOSE ceiling and floor prices")
def _band_hose(rng) -> Draft:
    return _band_draft(rng, "vn.hose", False)


@register("vn_band_hnx", "vn_market", 1, "HNX ceiling and floor prices")
def _band_hnx(rng) -> Draft:
    return _band_draft(rng, "vn.hnx", False)


@register("vn_band_upcom", "vn_market", 1, "UPCoM ceiling and floor prices")
def _band_upcom(rng) -> Draft:
    return _band_draft(rng, "vn.upcom", False)


@register("vn_band_first_day", "vn_market", 2, "Wide band on a first listing day")
def _band_first(rng) -> Draft:
    return _band_draft(rng, rng.choice(sorted(_VENUES)), True)


@register("vn_tick_size", "vn_market", 1, "HOSE tick size at a price")
def _tick(rng) -> Draft:
    rules = get_market("vn.hose")
    price = rng.choice(
        [
            rng.randrange(1_000, 10_000, 10),
            rng.randrange(10_000, 50_000, 50),
            rng.randrange(50_000, 300_000, 100),
        ]
    )
    tick = int(rules.ticks.tick(Decimal(price)))
    steps = rules.ticks.steps
    return Draft(
        {"price": price},
        "vietquant.markets.base.TickLadder.tick",
        number_key(tick, 0, unit="VND"),
        lambda L: [
            t(
                L,
                f"What is the HOSE tick size for a stock priced at {vnd(price, L)}?",
                f"Bước giá trên HOSE của cổ phiếu giá {vnd(price, L)} là bao nhiêu?",
            ),
            t(
                L,
                f"A HOSE stock trades at {vnd(price, L)}. What is its minimum price step?",
                f"Cổ phiếu HOSE đang giao dịch ở {vnd(price, L)}. Bước giá tối thiểu là bao nhiêu?",
            ),
        ],
        lambda L: [
            t(L, "HOSE stock tick ladder: ", "Thang bước giá cổ phiếu HOSE: ")
            + "; ".join(f"≥ {whole(float(b), L)}: {whole(float(s), L)}" for b, s in steps)
            + ".",
            t(
                L,
                f"{vnd(price, L)} falls in the band with tick {vnd(tick, L)}.",
                f"{vnd(price, L)} thuộc khoảng có bước giá {vnd(tick, L)}.",
            ),
        ],
        lambda L: vnd(tick, L),
    )


@register("vn_round_trip_cost", "vn_market", 2, "Fees and sale tax of a VN round trip")
def _cost(rng) -> Draft:
    rules = get_market("vn.hose")
    qty = rng.randrange(1, 50) * 100
    buy = rng.randrange(10_000, 80_000, 50)
    sell = rules.ticks.round(Decimal(buy) * Decimal(str(1 + rng.uniform(-0.1, 0.15))))
    fb = rules.fees.fee(Side.BUY, Decimal(qty), Decimal(buy), rules.multiplier)
    fs = rules.fees.fee(Side.SELL, Decimal(qty), sell, rules.multiplier)
    total = float(fb + fs)
    c, tx = rules.fees.commission_bps, rules.fees.sell_tax_bps
    return Draft(
        {"qty": qty, "buy": buy, "sell": int(sell)},
        "vietquant.markets.base.FeeSchedule.fee",
        number_key(total, 0, unit="VND"),
        lambda L: [
            t(
                L,
                f"You buy {whole(qty, L)} HOSE shares at {vnd(buy, L)} and later sell them at "
                f"{vnd(int(sell), L)}. With a {num(float(c), L, 0)} bps commission on each side "
                f"and a {num(float(tx), L, 0)} bps tax on the sale, what are the total costs?",
                f"Mua {whole(qty, L)} cổ phiếu HOSE giá {vnd(buy, L)} rồi bán giá "
                f"{vnd(int(sell), L)}. Phí môi giới {num(float(c), L, 0)} bps mỗi chiều và thuế "
                f"{num(float(tx), L, 0)} bps khi bán: tổng chi phí là bao nhiêu?",
            ),
            t(
                L,
                f"Round trip of {whole(qty, L)} shares: buy {vnd(buy, L)}, sell "
                f"{vnd(int(sell), L)}. Commission {num(float(c), L, 0)} bps per side, sale tax "
                f"{num(float(tx), L, 0)} bps. Total cost in VND?",
                f"Một vòng mua bán {whole(qty, L)} cổ phiếu: mua {vnd(buy, L)}, bán "
                f"{vnd(int(sell), L)}. Phí {num(float(c), L, 0)} bps mỗi chiều, thuế bán "
                f"{num(float(tx), L, 0)} bps. Tổng chi phí bằng đồng?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Buy value {vnd(qty * buy, L)}; commission {vnd(float(fb), L)}.",
                f"Giá trị mua {vnd(qty * buy, L)}; phí {vnd(float(fb), L)}.",
            ),
            t(
                L,
                f"Sell value {vnd(qty * int(sell), L)}; commission + tax {vnd(float(fs), L)}.",
                f"Giá trị bán {vnd(qty * int(sell), L)}; phí + thuế {vnd(float(fs), L)}.",
            ),
            t(L, f"Total {vnd(total, L)}.", f"Tổng {vnd(total, L)}."),
        ],
        lambda L: vnd(total, L),
    )


def _trade_day(rng, cal) -> date:
    d = date(2026, 1, 2) + timedelta(days=rng.randrange(0, 360))
    while not cal.is_trading_day(d):
        d += timedelta(days=1)
    return d


@register("vn_settlement_date", "vn_market", 2, "Settlement date T+n with VN holidays")
def _settle(rng) -> Draft:
    rules = get_market("vn.hose")
    trade = _trade_day(rng, rules.calendar)
    n = rules.settlement_days
    settle = rules.calendar.add_trading_days(trade, n)
    return Draft(
        {"trade": trade.isoformat()},
        "vietquant.markets.base.TradingCalendar.add_trading_days",
        Answer("date", settle.isoformat()),
        lambda L: [
            t(
                L,
                f"Shares are bought on HOSE on {day(trade, L)}. On which date do they settle "
                f"(T+{n} trading days, Vietnamese holidays observed)?",
                f"Cổ phiếu được mua trên HOSE ngày {day(trade, L)}. Ngày thanh toán là ngày nào "
                f"(T+{n} ngày giao dịch, tính cả ngày nghỉ lễ Việt Nam)?",
            ),
            t(
                L,
                f"Trade date {day(trade, L)} on HOSE. Give the settlement date.",
                f"Ngày giao dịch {day(trade, L)} trên HOSE. Cho biết ngày thanh toán.",
            ),
        ],
        lambda L: [
            t(
                L,
                f"HOSE settles T+{n} in trading days; weekends and holidays are skipped.",
                f"HOSE thanh toán T+{n} theo ngày giao dịch, bỏ qua cuối tuần và ngày lễ.",
            ),
            t(
                L,
                f"Counting {n} trading days after {day(trade, L)} gives {day(settle, L)}.",
                f"Đếm {n} ngày giao dịch sau {day(trade, L)} được {day(settle, L)}.",
            ),
        ],
        lambda L: day(settle, L),
    )


@register("vn_trading_days", "vn_market", 2, "Number of HOSE trading days in a date range")
def _tdays(rng) -> Draft:
    cal = get_market("vn.hose").calendar
    start = date(2026, 1, 1) + timedelta(days=rng.randrange(0, 300))
    end = start + timedelta(days=rng.randrange(10, 40))
    n = len(cal.trading_days(start, end))
    return Draft(
        {"start": start.isoformat(), "end": end.isoformat()},
        "vietquant.markets.base.TradingCalendar.trading_days",
        number_key(n, 0, unit="days"),
        lambda L: [
            t(
                L,
                f"How many HOSE trading days are there from {day(start, L)} to {day(end, L)}, "
                "both included?",
                f"Từ {day(start, L)} đến {day(end, L)} (tính cả hai đầu) có bao nhiêu ngày giao "
                "dịch trên HOSE?",
            ),
            t(
                L,
                f"Count the HOSE sessions between {day(start, L)} and {day(end, L)} inclusive.",
                f"Đếm số phiên giao dịch HOSE từ {day(start, L)} đến {day(end, L)}.",
            ),
        ],
        lambda L: [
            t(
                L,
                "Count weekdays and remove Vietnamese market holidays.",
                "Đếm ngày trong tuần và loại các ngày nghỉ lễ của thị trường Việt Nam.",
            ),
            t(L, f"Result: {n} trading days.", f"Kết quả: {n} ngày giao dịch."),
        ],
        lambda L: t(L, f"{n} trading days", f"{n} ngày giao dịch"),
    )


@register("vn30f_expiry", "derivatives_vn", 1, "Last trading day of a VN30 futures contract")
def _expiry(rng) -> Draft:
    year = rng.choice([2026, 2027])
    month = rng.randrange(1, 13)
    exp = vn30f_expiry(year, month)
    return Draft(
        {"year": year, "month": month},
        "vietquant.markets.vn.vn30f_expiry",
        Answer("date", exp.isoformat()),
        lambda L: [
            t(
                L,
                f"What is the last trading day of the VN30 index future expiring in "
                f"{month}/{year}?",
                f"Ngày giao dịch cuối cùng của hợp đồng tương lai VN30 đáo hạn tháng "
                f"{month}/{year} là ngày nào?",
            ),
            t(
                L,
                f"VN30F contract month {month}/{year}: give its expiry date.",
                f"Hợp đồng VN30F tháng {month}/{year}: cho biết ngày đáo hạn.",
            ),
        ],
        lambda L: [
            t(
                L,
                "Rule: the third Thursday of the month, or the previous trading day if it is "
                "a holiday.",
                "Quy tắc: thứ Năm tuần thứ ba của tháng, hoặc ngày giao dịch liền trước nếu trùng "
                "ngày nghỉ.",
            ),
            t(L, f"Expiry: {day(exp, L)}.", f"Ngày đáo hạn: {day(exp, L)}."),
        ],
        lambda L: day(exp, L),
    )


@register("vn30f_margin", "derivatives_vn", 1, "Initial margin of VN30F contracts")
def _margin(rng) -> Draft:
    rules = get_market("vn.vn30f")
    assert rules.margin is not None  # a futures profile carries its initial margin
    rate = float(rules.margin)
    price = round(rng.uniform(1100, 2100), 1)
    n = rng.randrange(1, 20)
    notional = price * float(rules.multiplier) * n
    im = notional * rate

    def terms(L):
        return t(
            L,
            f" The multiplier is {vnd(float(rules.multiplier), L)} per index point and the "
            f"initial margin rate {pct(rate, L, 0)} of notional.",
            f" Hệ số nhân là {vnd(float(rules.multiplier), L)} mỗi điểm chỉ số và tỷ lệ ký quỹ "
            f"ban đầu {pct(rate, L, 0)} giá trị danh nghĩa.",
        )

    return Draft(
        {"price": price, "contracts": n},
        "vietquant.markets.get_market('vn.vn30f') multiplier and margin",
        number_key(round(im), 0, unit="VND"),
        lambda L: [
            t(
                L,
                f"VN30F trades at {num(price, L, 1)} points.{terms(L)} What initial margin do "
                f"{n} contracts require?",
                f"VN30F đang ở {num(price, L, 1)} điểm.{terms(L)} Ký quỹ ban đầu cho {n} hợp đồng "
                "là bao nhiêu?",
            ),
            t(
                L,
                f"Compute the initial margin in VND for {n} VN30F contracts at "
                f"{num(price, L, 1)} points.{terms(L)}",
                f"Tính ký quỹ ban đầu (đồng) cho {n} hợp đồng VN30F ở mức {num(price, L, 1)} "
                f"điểm.{terms(L)}",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Multiplier {vnd(float(rules.multiplier), L)} per point; initial margin "
                f"{pct(rate, L, 0)}.",
                f"Hệ số nhân {vnd(float(rules.multiplier), L)} mỗi điểm; ký quỹ ban đầu "
                f"{pct(rate, L, 0)}.",
            ),
            t(
                L,
                f"Notional = {num(price, L, 1)} × {whole(float(rules.multiplier), L)} × {n} = "
                f"{vnd(notional, L)}.",
                f"Giá trị danh nghĩa = {num(price, L, 1)} × {whole(float(rules.multiplier), L)} "
                f"× {n} = {vnd(notional, L)}.",
            ),
            t(L, f"Margin = {vnd(round(im), L)}.", f"Ký quỹ = {vnd(round(im), L)}."),
        ],
        lambda L: vnd(round(im), L),
    )


@register("vn30f_net_pnl", "derivatives_vn", 2, "Net P&L of a VN30F round trip after costs")
def _pnl(rng) -> Draft:
    rules = get_market("vn.vn30f")
    entry = round(rng.uniform(1100, 2100), 1)
    exit_ = round(entry + rng.uniform(-40, 40), 1)
    n = rng.randrange(1, 10)
    mult = rules.multiplier
    gross = (Decimal(str(exit_)) - Decimal(str(entry))) * mult * n
    fees = rules.fees.fee(Side.BUY, Decimal(n), Decimal(str(entry)), mult) + rules.fees.fee(
        Side.SELL, Decimal(n), Decimal(str(exit_)), mult
    )
    net = float(gross - fees)

    def costs(L):
        return t(
            L,
            f"{vnd(float(rules.fees.per_contract), L)} per contract per side plus "
            f"{num(float(rules.fees.commission_bps), L, 2)} bps of notional per fill",
            f"{vnd(float(rules.fees.per_contract), L)} mỗi hợp đồng mỗi chiều cộng "
            f"{num(float(rules.fees.commission_bps), L, 2)} bps giá trị danh nghĩa mỗi lần khớp",
        )

    return Draft(
        {"entry": entry, "exit": exit_, "contracts": n},
        "vietquant.markets.base.FeeSchedule.fee",
        number_key(net, 0, unit="VND"),
        lambda L: [
            t(
                L,
                f"Long {n} VN30F contracts at {num(entry, L, 1)}, closed at {num(exit_, L, 1)}. "
                f"Costs: {costs(L)}. Net P&L in VND?",
                f"Mua {n} hợp đồng VN30F ở {num(entry, L, 1)}, đóng ở {num(exit_, L, 1)}. Chi phí: "
                f"{costs(L)}. Lãi/lỗ ròng bằng đồng?",
            ),
            t(
                L,
                f"Compute the net result in VND of buying {n} VN30F at {num(entry, L, 1)} and "
                f"selling at {num(exit_, L, 1)}, the multiplier being "
                f"{vnd(float(mult), L)} per point and the costs {costs(L)}.",
                f"Tính kết quả ròng (đồng) khi mua {n} VN30F ở {num(entry, L, 1)} và bán ở "
                f"{num(exit_, L, 1)}, với hệ số nhân {vnd(float(mult), L)} mỗi điểm và chi phí "
                f"{costs(L)}.",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Gross = ({num(exit_, L, 1)} − {num(entry, L, 1)}) × "
                f"{whole(float(mult), L)} × {n} = {vnd(float(gross), L)}.",
                f"Lãi gộp = ({num(exit_, L, 1)} − {num(entry, L, 1)}) × "
                f"{whole(float(mult), L)} × {n} = {vnd(float(gross), L)}.",
            ),
            t(
                L,
                f"Costs on both fills = {vnd(float(fees), L)}.",
                f"Chi phí hai lần khớp = {vnd(float(fees), L)}.",
            ),
            t(L, f"Net = {vnd(net, L)}.", f"Ròng = {vnd(net, L)}."),
        ],
        lambda L: vnd(net, L),
    )
