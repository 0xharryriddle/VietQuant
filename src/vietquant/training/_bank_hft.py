"""Exercise bank: microstructure, market making, execution and HFT (private; see ``tasks``).

Stages 4 and 6 of the course.  Prices in the markout and order-flow questions are integer ticks
of the hft tape; the keys come from ``hft.markout``, ``market.micro``, ``optimal``,
``features.microstructure`` and ``hft.calibrate`` run on the numbers the question shows.
"""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

from vietquant.ask.analyses import welch
from vietquant.features.microstructure import roll_spread
from vietquant.hft import events as ev
from vietquant.hft.calibrate import LatencyStats
from vietquant.hft.markout import Execution, MidPath, adverse_selection, markouts
from vietquant.market.book import BookLevel, BookSnapshot
from vietquant.market.micro import order_flow_imbalance
from vietquant.optimal import glft_asymptotic, sqrt_impact
from vietquant.rl.analytic import as_quotes
from vietquant.training._bank_concepts import _choice
from vietquant.training._bankkit import num, number_key, t, whole
from vietquant.training.records import Answer
from vietquant.training.tasks import Draft, register

MS = 1_000_000  # nanoseconds per millisecond


def _list(values, lang: str, decimals: int = 2) -> str:
    sep = "; " if lang == "vi" else ", "
    return sep.join(num(v, lang, decimals) for v in values)


def _json_pair(first: str, a: float, second: str, b: float, decimals: int) -> str:
    return f'{{"{first}": {a:.{decimals}f}, "{second}": {b:.{decimals}f}}}'


def _pair_key(first: str, a: float, second: str, b: float, decimals: int) -> Answer:
    return Answer(
        "json", {first: float(a), second: float(b)}, rel=0.0, abs_tol=0.51 * 10.0**-decimals
    )


# ------------------------------------------------------------------------------ stage 4: books


@register("roll_spread_est", "microstructure", 3, "Roll estimate of the effective spread")
def _roll(rng) -> Draft:
    for _ in range(200):
        c = rng.choice([0.05, 0.10, 0.15])
        mid, prices = 50.0, []
        for _ in range(8):
            mid += rng.choice([-0.1, 0.0, 0.0, 0.1])
            prices.append(round(mid + c * rng.choice([-1, 1]), 2))
        spread = roll_spread(prices, window=len(prices) - 1, floor_zero=False)[-1]
        if spread and spread < 1.0:
            break
    else:  # pragma: no cover - a negative covariance appears within a few draws
        raise RuntimeError("no draw with a negative serial covariance")
    dp = [b - a for a, b in zip(prices, prices[1:], strict=False)]
    a_, b_ = dp[1:], dp[:-1]
    ma, mb = sum(a_) / len(a_), sum(b_) / len(b_)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a_, b_, strict=True)) / (len(a_) - 1)
    return Draft(
        {"prices": prices},
        "vietquant.features.microstructure.roll_spread",
        number_key(spread, 3),
        lambda L: [
            t(
                L,
                f"Eight consecutive trade prices: {_list(prices, L)}. Estimate the effective "
                "spread with Roll's formula 2·√(−Cov(Δp_t, Δp_(t−1))), where the covariance is "
                "taken over the 6 pairs of consecutive price changes, each series centred by "
                "its own mean over those pairs, with divisor 5 (pairs − 1).",
                f"Tám giá khớp liên tiếp: {_list(prices, L)}. Ước lượng chênh lệch mua bán hiệu "
                "dụng theo công thức Roll 2·√(−Cov(Δp_t, Δp_(t−1))), với hiệp phương sai lấy "
                "trên 6 cặp thay đổi giá liên tiếp, mỗi chuỗi trừ trung bình riêng của nó trên "
                "các cặp đó, chia cho 5 (số cặp − 1).",
            ),
            t(
                L,
                f"Trade prices {_list(prices, L)}: Roll spread from the serial covariance of "
                "price changes (6 pairs, each centred by its own mean, divisor 5).",
                f"Giá khớp {_list(prices, L)}: chênh lệch Roll từ hiệp phương sai chuỗi của "
                "thay đổi giá (6 cặp, mỗi chuỗi trừ trung bình riêng, chia 5).",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Price changes: {_list(dp, L)}.",
                f"Thay đổi giá: {_list(dp, L)}.",
            ),
            f"Cov(Δp_t, Δp_(t−1)) = {num(cov, L, 5)} "
            + t(L, "(negative: a bounce).", "(âm: có bật giá)."),
            f"2·√({num(-cov, L, 5)}) = {num(spread, L, 4)}.",
        ],
        lambda L: num(spread, L, 3),
    )


def _snapshot(ts: int, bid: int, qb: int, ask: int, qa: int) -> BookSnapshot:
    return BookSnapshot(
        ts,
        (BookLevel(Decimal(bid), Decimal(qb), 1),),
        (BookLevel(Decimal(ask), Decimal(qa), 1),),
    )


@register("ofi_event", "microstructure", 2, "Order-flow imbalance of one best-quote update")
def _ofi(rng) -> Draft:
    pb0 = rng.randrange(95, 105)
    pa0 = pb0 + rng.choice([1, 2])
    qb0, qa0 = rng.randrange(10, 90), rng.randrange(10, 90)
    pb1 = pb0 + rng.choice([-1, 0, 0, 1])
    pa1 = pa0 + rng.choice([-1, 0, 0, 1])
    if pb1 >= pa1:
        pa1 = pb1 + 1
    qb1, qa1 = rng.randrange(10, 90), rng.randrange(10, 90)
    flow = order_flow_imbalance(
        [_snapshot(0, pb0, qb0, pa0, qa0), _snapshot(1, pb1, qb1, pa1, qa1)]
    )[1]
    terms = [
        (">=", qb1, pb1 >= pb0, 1),
        ("<=", qb0, pb1 <= pb0, -1),
        ("<=", qa1, pa1 <= pa0, -1),
        (">=", qa0, pa1 >= pa0, 1),
    ]
    return Draft(
        {"before": [pb0, qb0, pa0, qa0], "after": [pb1, qb1, pa1, qa1]},
        "vietquant.market.micro.order_flow_imbalance",
        number_key(flow, 0, unit="lots"),
        lambda L: [
            t(
                L,
                f"The best quotes change from bid {pb0} x {qb0} lots / ask {pa0} x {qa0} lots "
                f"to bid {pb1} x {qb1} lots / ask {pa1} x {qa1} lots. Compute the order-flow "
                "imbalance e = 1[Pb' ≥ Pb]·qb' − 1[Pb' ≤ Pb]·qb − 1[Pa' ≤ Pa]·qa' + "
                "1[Pa' ≥ Pa]·qa (primes: after). Answer in lots.",
                f"Các giá tốt nhất đổi từ mua {pb0} x {qb0} lô / bán {pa0} x {qa0} lô sang "
                f"mua {pb1} x {qb1} lô / bán {pa1} x {qa1} lô. Tính mất cân bằng dòng lệnh "
                "e = 1[Pb' ≥ Pb]·qb' − 1[Pb' ≤ Pb]·qb − 1[Pa' ≤ Pa]·qa' + 1[Pa' ≥ Pa]·qa "
                "(dấu ' là sau). Trả lời theo lô.",
            ),
            t(
                L,
                f"Order-flow imbalance (Cont–Kukanov–Stoikov) of the update bid {pb0}/{qb0} → "
                f"{pb1}/{qb1} and ask {pa0}/{qa0} → {pa1}/{qa1} (price/lots)?",
                f"Mất cân bằng dòng lệnh (Cont–Kukanov–Stoikov) của cập nhật bên mua "
                f"{pb0}/{qb0} → {pb1}/{qb1} và bên bán {pa0}/{qa0} → {pa1}/{qa1} (giá/lô)?",
            ),
        ],
        lambda L: [
            t(
                L,
                "Bid side: "
                + ("+" + str(qb1) if terms[0][2] else "0")
                + " (price not lower) and "
                + ("−" + str(qb0) if terms[1][2] else "0")
                + " (price not higher).",
                "Bên mua: "
                + ("+" + str(qb1) if terms[0][2] else "0")
                + " (giá không thấp hơn) và "
                + ("−" + str(qb0) if terms[1][2] else "0")
                + " (giá không cao hơn).",
            ),
            t(
                L,
                "Ask side: "
                + ("−" + str(qa1) if terms[2][2] else "0")
                + " (price not higher) and "
                + ("+" + str(qa0) if terms[3][2] else "0")
                + " (price not lower).",
                "Bên bán: "
                + ("−" + str(qa1) if terms[2][2] else "0")
                + " (giá không cao hơn) và "
                + ("+" + str(qa0) if terms[3][2] else "0")
                + " (giá không thấp hơn).",
            ),
            f"e = {whole(flow, L)}.",
        ],
        lambda L: t(L, f"{whole(flow, L)} lots", f"{whole(flow, L)} lô"),
    )


# ------------------------------------------------------------------------------ stage 4: markouts


def _fill_tape(regimes: list[tuple[int, int, int]], end_ms: int) -> list[ev.Event]:
    """Tape of integer-tick books: ``(time_ms, bid, ask)`` regimes, each replacing the last."""
    out: list[ev.Event] = []
    previous: tuple[int, int] | None = None
    for ms, bid, ask in regimes:
        ts = ms * MS
        if previous is not None:
            out.append(ev.depth_event(ts, ts, 1, previous[0], 0))
            out.append(ev.depth_event(ts, ts, -1, previous[1], 0))
        out.append(ev.depth_event(ts, ts, 1, bid, 5))
        out.append(ev.depth_event(ts, ts, -1, ask, 5))
        previous = (bid, ask)
    assert previous is not None
    out.append(ev.depth_event(end_ms * MS, end_ms * MS, 1, previous[0], 6))  # size change only
    return out


def _scenario(rng) -> dict:
    """One maker fill: side, spread, arrival mid, and the mid one second later (ticks)."""
    side = rng.choice([1, -1])
    half = rng.choice([1, 2])
    mid = rng.randrange(20_000, 60_000)
    return {
        "side": side,
        "half": half,
        "mid": mid,
        "later": mid + rng.randint(-8, 5) * side,  # drift in the fill's favour: -8..+5 ticks
    }


def _price_text(ticks: int, tick: float, lang: str) -> str:
    return num(ticks * tick, lang, 2)


@register("maker_markout", "market_making", 2, "One-second markout of a passive fill")
def _markout(rng) -> Draft:
    sc, tick = _scenario(rng), rng.choice([0.1, 0.5])

    def px(ticks: int, lang: str) -> str:
        return _price_text(ticks, tick, lang)

    bid, ask = sc["mid"] - sc["half"], sc["mid"] + sc["half"]
    fill = ask if sc["side"] == -1 else bid
    later_bid, later_ask = sc["later"] - sc["half"], sc["later"] + sc["half"]
    tape = _fill_tape([(0, bid, ask), (600, later_bid, later_ask)], 5_000)
    report = markouts(
        [Execution(300 * MS, sc["side"], float(fill), 1.0, "maker")], MidPath(tape), [1_000]
    )
    g = report.overall
    mo, cap, drift = g.markout[1_000], g.capture[1_000], g.drift[1_000]
    assert mo is not None and cap is not None and drift is not None  # the one fill is measured
    sell = sc["side"] == -1
    word = ("sold", "bán") if sell else ("bought", "mua")
    return Draft(
        {"tick": tick, **sc, "fill": fill},
        "vietquant.hft.markout.markouts",
        number_key(mo, 2, unit="bps"),
        lambda L: [
            t(
                L,
                f"Your resting order is hit: you {word[0]} at {px(fill, L)} "
                f"(book bid {px(bid, L)} / ask {px(ask, L)}, mid "
                f"{px(sc['mid'], L)}). One second later the mid is "
                f"{px(sc['later'], L)}. What is the 1-second markout in basis "
                "points of the fill price? Use s·(mid_later − fill) / fill with s = +1 for a "
                "buy and −1 for a sell.",
                f"Lệnh chờ của bạn bị khớp: bạn {word[1]} tại {px(fill, L)} "
                f"(sổ lệnh mua {px(bid, L)} / bán {px(ask, L)}, giá giữa "
                f"{px(sc['mid'], L)}). Một giây sau giá giữa là "
                f"{px(sc['later'], L)}. Markout 1 giây theo điểm cơ bản của giá "
                "khớp là bao nhiêu? Dùng s·(giá giữa sau − giá khớp) / giá khớp với s = +1 khi "
                "mua và −1 khi bán.",
            ),
            t(
                L,
                f"Passive fill, {word[0]} at {px(fill, L)}; mid before "
                f"{px(sc['mid'], L)}, mid after 1 s {px(sc['later'], L)}. "
                "Markout in bps (s = +1 buy, −1 sell)?",
                f"Khớp lệnh chờ, {word[1]} tại {px(fill, L)}; giá giữa trước "
                f"{px(sc['mid'], L)}, giá giữa sau 1 giây {px(sc['later'], L)}. "
                "Markout theo bps (s = +1 mua, −1 bán)?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Capture = s·(mid_before − fill) / fill = {num(cap, L, 2)} bps.",
                f"Thu được = s·(giá giữa trước − giá khớp) / giá khớp = {num(cap, L, 2)} bps.",
            ),
            t(
                L,
                f"Drift = s·(mid_after − mid_before) / fill = {num(drift, L, 2)} bps.",
                f"Trôi = s·(giá giữa sau − giá giữa trước) / giá khớp = {num(drift, L, 2)} bps.",
            ),
            t(
                L,
                f"Markout = capture + drift = {num(mo, L, 2)} bps.",
                f"Markout = thu được + trôi = {num(mo, L, 2)} bps.",
            ),
        ],
        lambda L: f"{num(mo, L, 2)} bps",
    )


@register("maker_net_edge", "market_making", 3, "Net edge of passive fills after the maker fee")
def _net_edge(rng) -> Draft:
    tick = rng.choice([0.1, 0.5])

    def px(ticks: int, lang: str) -> str:
        return _price_text(ticks, tick, lang)

    fee = rng.choice([-0.5, 0.0, 0.5, 1.5])
    scenarios = [_scenario(rng) for _ in range(4)]
    regimes, fills = [], []
    for i, sc in enumerate(scenarios):
        start = i * 10_000
        bid, ask = sc["mid"] - sc["half"], sc["mid"] + sc["half"]
        regimes += [
            (start, bid, ask),
            (start + 600, sc["later"] - sc["half"], sc["later"] + sc["half"]),
        ]
        price = ask if sc["side"] == -1 else bid
        fills.append(Execution((start + 300) * MS, sc["side"], float(price), 1.0, "maker", fee))
    report = markouts(fills, MidPath(_fill_tape(regimes, 45_000)), [1_000])
    summary = adverse_selection(report, 1_000, liquidity="maker")
    per_fill = []
    for f, sc in zip(fills, scenarios, strict=True):
        per_fill.append(f.side * (sc["later"] - f.price) / f.price * 1e4)
    rows = list(zip(fills, scenarios, per_fill, strict=True))
    net, mean = summary.net_edge_bps, summary.markout_bps
    assert net is not None and mean is not None  # four maker fills are measured
    return Draft(
        {
            "tick": tick,
            "fee_bps": fee,
            "fills": [[f.side, f.price, sc["mid"], sc["later"]] for f, sc, _ in rows],
        },
        "vietquant.hft.markout.adverse_selection",
        number_key(net, 2, unit="bps"),
        lambda L: [
            t(
                L,
                "Four passive fills with their prices, and the mid one second later "
                "(side +1 = you bought, −1 = you sold; prices in quote currency):\n"
                + "\n".join(
                    f"{i}. side {f.side:+d}, fill {_price_text(int(f.price), tick, L)}, mid 1 s "
                    f"later {px(sc['later'], L)}"
                    for i, (f, sc, _) in enumerate(rows, 1)
                )
                + f"\nThe maker fee is {num(fee, L, 1)} bps of notional (negative = rebate). "
                "What is the average edge per fill after the fee: the mean of "
                "s·(mid_later − fill) / fill in bps, minus the fee?",
                "Bốn lệnh chờ đã khớp, kèm giá khớp và giá giữa một giây sau "
                "(bên +1 = bạn mua, −1 = bạn bán; giá theo tiền định giá):\n"
                + "\n".join(
                    f"{i}. bên {f.side:+d}, giá khớp {_price_text(int(f.price), tick, L)}, giá "
                    f"giữa sau 1 giây {px(sc['later'], L)}"
                    for i, (f, sc, _) in enumerate(rows, 1)
                )
                + f"\nPhí maker là {num(fee, L, 1)} bps trên giá trị giao dịch (âm = hoàn phí). "
                "Lợi thế trung bình mỗi lệnh sau phí là bao nhiêu: trung bình của "
                "s·(giá giữa sau − giá khớp) / giá khớp theo bps, trừ phí?",
            ),
        ],
        lambda L: [
            t(
                L,
                "Markouts (bps): " + _list(per_fill, L, 2) + ".",
                "Markout (bps): " + _list(per_fill, L, 2) + ".",
            ),
            t(
                L,
                f"Mean markout = {num(mean, L, 3)} bps; "
                f"minus the fee {num(fee, L, 1)} bps gives {num(net, L, 3)} bps.",
                f"Markout trung bình = {num(mean, L, 3)} bps; trừ phí "
                f"{num(fee, L, 1)} bps được {num(net, L, 3)} bps.",
            ),
        ],
        lambda L: f"{num(net, L, 2)} bps",
    )


# ------------------------------------------------------------------------------ stage 4: quoting


def _as_inputs(rng) -> tuple[float, int, float, float, float, float]:
    mid = round(rng.uniform(80.0, 120.0), 2)
    q = rng.choice([-6, -4, -2, 2, 3, 5, 8])
    gamma = rng.choice([0.05, 0.1, 0.2])
    sigma = rng.choice([1.0, 1.5, 2.0])
    k = rng.choice([1.0, 1.5, 3.0])
    tau = rng.choice([0.5, 1.0])
    return mid, q, gamma, sigma, k, tau


@register("as_quotes", "market_making", 3, "Avellaneda–Stoikov reservation price and quotes")
def _as(rng) -> Draft:
    mid, q, gamma, sigma, k, tau = _as_inputs(rng)
    quote = as_quotes(mid, q, gamma=gamma, sigma=sigma, k=k, tau=tau)
    return Draft(
        {"mid": mid, "q": q, "gamma": gamma, "sigma": sigma, "k": k, "tau": tau},
        "vietquant.rl.analytic.as_quotes",
        _pair_key("bid", quote.bid, "ask", quote.ask, 2),
        lambda L: [
            t(
                L,
                f"An Avellaneda–Stoikov market maker sees mid {num(mid, L, 2)}, holds "
                f"inventory q = {q:+d}, has risk aversion γ = {num(gamma, L, 2)}, volatility "
                f"σ = {num(sigma, L, 1)} (price per √time), fill-intensity decay k = "
                f"{num(k, L, 1)} and {num(tau, L, 1)} time units left. The reservation price is "
                "r = s − q·γ·σ²·τ and the total spread is γσ²τ + (2/γ)·ln(1 + γ/k), centred "
                'on r. Give the bid and ask as JSON {"bid", "ask"}.',
                f"Một nhà tạo lập thị trường Avellaneda–Stoikov thấy giá giữa {num(mid, L, 2)}, "
                f"đang giữ tồn kho q = {q:+d}, ngại rủi ro γ = {num(gamma, L, 2)}, độ biến "
                f"động σ = {num(sigma, L, 1)} (giá mỗi √thời gian), hệ số suy giảm cường độ "
                f"khớp k = {num(k, L, 1)} và còn {num(tau, L, 1)} đơn vị thời gian. Giá bảo "
                "lưu là r = s − q·γ·σ²·τ và tổng chênh lệch là γσ²τ + (2/γ)·ln(1 + γ/k), đặt "
                'quanh r. Cho giá mua và giá bán dạng JSON {"bid", "ask"}.',
            ),
        ],
        lambda L: [
            f"r = {num(mid, L, 2)} − ({q:+d})·{num(gamma, L, 2)}·{num(sigma, L, 1)}²·"
            f"{num(tau, L, 1)} = {num(quote.reservation, L, 4)}.",
            f"{t(L, 'Spread', 'Chênh lệch')} = {num(quote.spread, L, 4)}.",
            f"bid = r − spread/2 = {num(quote.bid, L, 4)}; "
            f"ask = r + spread/2 = {num(quote.ask, L, 4)}.",
        ],
        lambda L: _json_pair("bid", quote.bid, "ask", quote.ask, 2),
    )


def _glft_inputs(rng) -> dict:
    return {
        "a": rng.choice([1.5, 2.0, 3.0, 4.0]),
        "k": rng.choice([0.03, 0.04, 0.06, 0.08]),
        "gamma": rng.choice([0.02, 0.05, 0.1]),
        "sigma": rng.choice([6.0, 8.0, 10.0, 12.0]),
    }


@register("glft_half_spread", "market_making", 3, "Stationary GLFT half-spread")
def _glft_half(rng) -> Draft:
    p = _glft_inputs(rng)
    g = glft_asymptotic(a=p["a"], k=p["k"], gamma=p["gamma"], sigma=p["sigma"])
    return Draft(
        p,
        "vietquant.optimal.market_making.glft_asymptotic",
        number_key(g.half_spread, 2, unit="ticks"),
        lambda L: [
            t(
                L,
                f"Use the stationary Guéant–Lehalle–Fernandez-Tapia quotes with order size "
                "Δ = 1 and ξ = γ. Fill intensity at depth δ is A·e^(−kδ) with "
                f"A = {num(p['a'], L, 1)} "
                f"and k = {num(p['k'], L, 2)} per tick; risk aversion γ = {num(p['gamma'], L, 2)}; "
                f"volatility σ = {num(p['sigma'], L, 1)} ticks. The half-spread is "
                "c₁ + (Δ/2)·σ·c₂ with c₁ = ln(1 + γΔ/k) / (γΔ) and "
                "c₂ = √[γ / (2AΔk) · (1 + γΔ/k)^(k/(γΔ) + 1)]. What is it, in ticks?",
                f"Dùng báo giá dừng của Guéant–Lehalle–Fernandez-Tapia với cỡ lệnh Δ = 1 và "
                f"ξ = γ. Cường độ khớp ở độ sâu δ là A·e^(−kδ) với A = {num(p['a'], L, 1)} và "
                f"k = {num(p['k'], L, 2)} mỗi tick; ngại rủi ro γ = {num(p['gamma'], L, 2)}; "
                f"độ biến động σ = {num(p['sigma'], L, 1)} tick. Nửa chênh lệch là "
                "c₁ + (Δ/2)·σ·c₂ với c₁ = ln(1 + γΔ/k) / (γΔ) và "
                "c₂ = √[γ / (2AΔk) · (1 + γΔ/k)^(k/(γΔ) + 1)]. Giá trị đó là bao nhiêu tick?",
            ),
        ],
        lambda L: [
            f"c₁ = {num(g.c1, L, 4)}; c₂ = {num(g.c2, L, 4)}.",
            f"{num(g.c1, L, 4)} + 0,5 × {num(p['sigma'], L, 1)} × {num(g.c2, L, 4)} = "
            f"{num(g.half_spread, L, 4)}"
            if L == "vi"
            else f"{num(g.c1, L, 4)} + 0.5 × {num(p['sigma'], L, 1)} × {num(g.c2, L, 4)} = "
            f"{num(g.half_spread, L, 4)}",
        ],
        lambda L: t(L, f"{num(g.half_spread, L, 2)} ticks", f"{num(g.half_spread, L, 2)} tick"),
    )


@register("glft_skewed_quote", "market_making", 3, "GLFT bid and ask for a long inventory")
def _glft_quote(rng) -> Draft:
    p = _glft_inputs(rng)
    fair = float(rng.randrange(900, 1100))
    q = rng.choice([1, 2, 3, -1, -2])
    g = glft_asymptotic(a=p["a"], k=p["k"], gamma=p["gamma"], sigma=p["sigma"])
    bid, ask = g.quotes(fair, q)
    return Draft(
        {**p, "fair": fair, "q": q},
        "vietquant.optimal.market_making.GLFTAsymptotic.quotes",
        _pair_key("bid", bid, "ask", ask, 2),
        lambda L: [
            t(
                L,
                f"The stationary GLFT quotes for A = {num(p['a'], L, 1)}, k = {num(p['k'], L, 2)} "
                f"per tick, γ = {num(p['gamma'], L, 2)}, σ = {num(p['sigma'], L, 1)} ticks, "
                f"Δ = 1 and ξ = γ have half-spread h = {num(g.half_spread, L, 4)} and skew "
                f"s = {num(g.skew, L, 4)} ticks per unit of inventory. Around a fair price of "
                f"{num(fair, L, 1)} with inventory q = {q:+d}, the bid is fair − (h + s·q) and "
                'the ask is fair + (h − s·q). Give both as JSON {"bid", "ask"}.',
                f"Báo giá GLFT dừng với A = {num(p['a'], L, 1)}, k = {num(p['k'], L, 2)} mỗi "
                f"tick, γ = {num(p['gamma'], L, 2)}, σ = {num(p['sigma'], L, 1)} tick, Δ = 1 và "
                f"ξ = γ có nửa chênh lệch h = {num(g.half_spread, L, 4)} và độ lệch s = "
                f"{num(g.skew, L, 4)} tick cho mỗi đơn vị tồn kho. Quanh giá hợp lý "
                f"{num(fair, L, 1)} với tồn kho q = {q:+d}, giá mua là fair − (h + s·q) và giá "
                'bán là fair + (h − s·q). Cho cả hai dạng JSON {"bid", "ask"}.',
            ),
        ],
        lambda L: [
            f"bid depth = {num(g.half_spread, L, 4)} + {num(g.skew, L, 4)} × ({q:+d}) = "
            f"{num(g.half_spread + g.skew * q, L, 4)}.",
            f"ask depth = {num(g.half_spread, L, 4)} − {num(g.skew, L, 4)} × ({q:+d}) = "
            f"{num(g.half_spread - g.skew * q, L, 4)}.",
            f"bid = {num(bid, L, 4)}; ask = {num(ask, L, 4)}.",
        ],
        lambda L: _json_pair("bid", bid, "ask", ask, 2),
    )


# ------------------------------------------------------------------------------ stage 4: impact


@register("sqrt_impact_cost", "execution", 2, "Square-root impact of a metaorder in bps")
def _sqrt(rng) -> Draft:
    volume = rng.randrange(10, 60) * 100_000
    size = round(volume * rng.choice([0.01, 0.02, 0.05, 0.1]))
    sigma = rng.choice([0.012, 0.018, 0.021, 0.03])
    y = rng.choice([0.8, 1.0, 1.2])
    impact = sqrt_impact(size, volume, sigma, y) * 1e4
    return Draft(
        {"size": size, "volume": volume, "sigma": sigma, "y": y},
        "vietquant.optimal.impact.sqrt_impact",
        number_key(impact, 1, unit="bps"),
        lambda L: [
            t(
                L,
                f"A metaorder of {whole(size, L)} shares trades in a stock with average daily "
                f"volume {whole(volume, L)} shares and daily volatility {num(sigma * 100, L, 1)}%. "
                f"With the square-root law impact = Y·σ·√(Q/V) and Y = {num(y, L, 1)}, what is "
                "the expected impact in basis points?",
                f"Một lệnh lớn {whole(size, L)} cổ phiếu giao dịch trong cổ phiếu có khối lượng "
                f"trung bình ngày {whole(volume, L)} cổ phiếu và biến động ngày "
                f"{num(sigma * 100, L, 1)}%. Với luật căn bậc hai impact = Y·σ·√(Q/V) và "
                f"Y = {num(y, L, 1)}, tác động kỳ vọng là bao nhiêu điểm cơ bản?",
            ),
            t(
                L,
                f"Square-root impact for Q = {whole(size, L)}, V = {whole(volume, L)}, "
                f"σ = {num(sigma * 100, L, 1)}% a day, Y = {num(y, L, 1)}: in bps?",
                f"Tác động căn bậc hai với Q = {whole(size, L)}, V = {whole(volume, L)}, "
                f"σ = {num(sigma * 100, L, 1)}%/ngày, Y = {num(y, L, 1)}: theo bps?",
            ),
        ],
        lambda L: [
            f"Q/V = {num(size / volume, L, 4)}; √(Q/V) = {num(math.sqrt(size / volume), L, 4)}.",
            f"{num(y, L, 1)} × {num(sigma, L, 4)} × {num(math.sqrt(size / volume), L, 4)} = "
            f"{num(impact / 1e4, L, 6)} = {num(impact, L, 2)} bps.",
        ],
        lambda L: f"{num(impact, L, 1)} bps",
    )


# ------------------------------------------------------------------------------ stage 6


@register("feed_latency_quantile", "hft_engineering", 2, "90th percentile of feed delay")
def _latency(rng) -> Draft:
    delays = [rng.randrange(8, 31) for _ in range(11)] + [rng.randrange(80, 260)]
    rng.shuffle(delays)
    stats = LatencyStats.from_samples(d * MS for d in delays)
    q90, mean = stats.q90 / MS, stats.mean / MS
    ordered = sorted(delays)
    return Draft(
        {"delays_ms": delays},
        "vietquant.hft.calibrate.LatencyStats",
        number_key(q90, 2, unit="ms"),
        lambda L: [
            t(
                L,
                "Feed delay of 12 market-data messages, measured as local receive time minus "
                f"the matching-engine timestamp (ms): {', '.join(str(d) for d in delays)}. "
                "What is the 90th percentile, by linear interpolation between order statistics "
                "at position 0.9·(n − 1)?",
                "Độ trễ nguồn dữ liệu của 12 thông điệp, đo bằng thời điểm nhận cục bộ trừ dấu "
                f"thời gian của máy khớp lệnh (ms): {', '.join(str(d) for d in delays)}. "
                "Phân vị 90, nội suy tuyến tính giữa các thống kê thứ tự tại vị trí "
                "0,9·(n − 1), là bao nhiêu?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Sorted: {', '.join(str(d) for d in ordered)}; mean = {num(mean, L, 2)} ms "
                "(the spike drags the mean far above the typical message).",
                f"Sắp xếp: {', '.join(str(d) for d in ordered)}; trung bình = {num(mean, L, 2)} "
                "ms (cú tăng vọt kéo trung bình cao hơn nhiều so với thông điệp điển hình).",
            ),
            f"{t(L, 'position', 'vị trí')} 0,9 × 11 = 9,9 → {ordered[9]} + 0,9 × "
            f"({ordered[10]} − {ordered[9]}) "
            f"= {num(q90, L, 2)}."
            if L == "vi"
            else f"position 0.9 × 11 = 9.9 → {ordered[9]} + 0.9 × ({ordered[10]} − {ordered[9]}) "
            f"= {num(q90, L, 2)}.",
        ],
        lambda L: f"{num(q90, L, 2)} ms",
    )


@register("queue_backlog", "hft_engineering", 2, "Delay that builds when a strategy cannot keep up")
def _backlog(rng) -> Draft:
    service_us = rng.choice([80, 100, 125, 150, 200])
    capacity = 1_000_000 // service_us
    rate = round(capacity * rng.choice([1.1, 1.25, 1.5, 2.0]), -2)
    seconds = rng.choice([5, 10, 30, 60])
    rho = rate * service_us / 1e6
    delay_ms = (rho - 1.0) * seconds * 1000.0
    return Draft(
        {"rate": rate, "service_us": service_us, "seconds": seconds},
        "single-server queue without discarding: a message arriving at T waits (λ·s − 1)·T",
        number_key(delay_ms, 0, unit="ms"),
        lambda L: [
            t(
                L,
                f"A feed delivers {whole(rate, L)} messages per second, and the strategy "
                f"needs {service_us} microseconds to process one message on its single thread. "
                f"Nothing is dropped and the queue is empty at the start. How many milliseconds "
                f"does a message that arrives {seconds} seconds after the start wait in the "
                "queue before the strategy starts processing it?",
                f"Một nguồn dữ liệu gửi {whole(rate, L)} thông điệp mỗi giây, và chiến lược cần "
                f"{service_us} micro giây để xử lý một thông điệp trên một luồng. Không bỏ sót "
                f"gì và lúc đầu hàng đợi trống. Một thông điệp đến sau {seconds} giây phải chờ "
                "trong hàng đợi bao nhiêu mili giây trước khi chiến lược bắt đầu xử lý nó?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Utilisation ρ = λ·s = {whole(rate, L)} × {service_us}e-6 = "
                f"{num(rho, L, 3)} > 1, so the backlog never clears.",
                f"Hệ số sử dụng ρ = λ·s = {whole(rate, L)} × {service_us}e-6 = "
                f"{num(rho, L, 3)} > 1, nên hàng đợi không bao giờ hết.",
            ),
            t(
                L,
                "The message being processed at T arrived at T/ρ, so it is "
                f"T·(1 − 1/ρ) = {num(seconds * (1.0 - 1.0 / rho) * 1000.0, L, 1)} ms old. The "
                "question asks for another quantity: the wait of the message that arrives at T.",
                "Thông điệp đang được xử lý tại T đến lúc T/ρ, nên nó đã cũ "
                f"T·(1 − 1/ρ) = {num(seconds * (1.0 - 1.0 / rho) * 1000.0, L, 1)} ms. Câu hỏi "
                "hỏi một đại lượng khác: thời gian chờ của thông điệp đến lúc T.",
            ),
            t(
                L,
                "By time T, λ·T messages have arrived and T/s have been processed, so λ·T − T/s "
                "wait ahead of the new message; working through them takes s·(λ·T − T/s) = "
                f"(ρ − 1)·T = {num(delay_ms, L, 1)} ms.",
                "Đến thời điểm T đã có λ·T thông điệp đến và T/s đã được xử lý, nên λ·T − T/s "
                "thông điệp chờ trước thông điệp mới; xử lý hết chúng mất s·(λ·T − T/s) = "
                f"(ρ − 1)·T = {num(delay_ms, L, 1)} ms.",
            ),
        ],
        lambda L: f"{whole(round(delay_ms), L)} ms",
    )


@register("notional_ticks_lots", "hft_engineering", 1, "Notional from integer ticks and lots")
def _notional(rng) -> Draft:
    tick = rng.choice([Decimal("0.1"), Decimal("0.5"), Decimal("0.01")])
    lot = rng.choice([Decimal("0.001"), Decimal("0.01"), Decimal("0.1")])
    n_price = rng.randrange(100_000, 900_000)
    n_lots = rng.randrange(100, 5_000)
    price = n_price * tick
    size = n_lots * lot
    notional = price * size
    # Decimal prints "0.001"; Vietnamese writes the decimal mark as a comma
    tick_text = {"en": str(tick), "vi": str(tick).replace(".", ",")}
    lot_text = {"en": str(lot), "vi": str(lot).replace(".", ",")}
    return Draft(
        {"tick": str(tick), "lot": str(lot), "ticks": n_price, "lots": n_lots},
        "Decimal arithmetic: price (quote/base) × size (base) = notional (quote)",
        number_key(float(notional), 2, unit="USDT"),
        lambda L: [
            t(
                L,
                f"A venue quotes BTC-USDT with tick size {tick} USDT and lot size {lot} BTC. "
                f"An order is at price {whole(n_price, L)} ticks for {whole(n_lots, L)} lots. "
                "What is its notional in USDT (price in USDT per BTC times size in BTC)?",
                f"Một sàn niêm yết BTC-USDT với bước giá {tick_text['vi']} USDT và bước khối "
                f"lượng {lot_text['vi']} BTC. Một lệnh có giá {whole(n_price, L)} tick, khối "
                f"lượng {whole(n_lots, L)} "
                "lô. Giá trị danh nghĩa của lệnh là bao nhiêu USDT (giá USDT mỗi BTC nhân khối "
                "lượng BTC)?",
            ),
        ],
        lambda L: [
            f"{t(L, 'Price', 'Giá')} = {whole(n_price, L)} × {tick_text[L]} = "
            f"{num(float(price), L, 2)} USDT/BTC.",
            f"{t(L, 'Size', 'Khối lượng')} = {whole(n_lots, L)} × {lot_text[L]} = "
            f"{num(float(size), L, 3)} BTC.",
            f"USDT/BTC × BTC = {num(float(notional), L, 2)} USDT.",
        ],
        lambda L: f"{num(float(notional), L, 2)} USDT",
    )


@register("ab_welch_t", "hft_engineering", 3, "Welch t-statistic of two live arms")
def _welch(rng) -> Draft:
    a = [round(rng.gauss(30.0, 40.0)) for _ in range(6)]
    b = [round(rng.gauss(10.0, 40.0)) for _ in range(6)]
    t_stat, _ = welch(a, b)
    return Draft(
        {"a": a, "b": b},
        "vietquant.ask.analyses.welch",
        number_key(t_stat, 2),
        lambda L: [
            t(
                L,
                f"A live A/B test alternates two quoting settings in randomised blocks. PnL per "
                f"block (USD), test arm: {', '.join(str(x) for x in a)}; control arm: "
                f"{', '.join(str(x) for x in b)}. Compute Welch's t = (mean_A − mean_B) / "
                "√(s_A²/n_A + s_B²/n_B) with sample variances (divisor n − 1).",
                f"Một thử nghiệm A/B trực tiếp luân phiên hai thiết lập báo giá theo các khối "
                f"ngẫu nhiên. Lãi lỗ mỗi khối (USD), nhóm thử: {', '.join(str(x) for x in a)}; "
                f"nhóm đối chứng: {', '.join(str(x) for x in b)}. Tính t của Welch = "
                "(trung bình_A − trung bình_B) / √(s_A²/n_A + s_B²/n_B) với phương sai mẫu "
                "(chia n − 1).",
            ),
        ],
        lambda L: [
            t(
                L,
                f"mean_A = {num(sum(a) / 6, L, 3)}, mean_B = {num(sum(b) / 6, L, 3)}.",
                f"trung bình_A = {num(sum(a) / 6, L, 3)}, trung bình_B = {num(sum(b) / 6, L, 3)}.",
            ),
            f"t = {num(t_stat, L, 4)}.",
        ],
        lambda L: num(t_stat, L, 2),
    )


@register("ab_blocks_needed", "hft_engineering", 3, "Blocks per arm needed to detect an effect")
def _blocks(rng) -> Draft:
    sd = rng.choice([100, 150, 200, 300])
    effect = rng.choice([20, 25, 40, 50])
    # the question states z = 1.96 and 0.84, so (z₀.₉₇₅ + z₀.₈₀)² = (280/100)², exactly
    exact = Fraction(2 * 280**2 * sd * sd, 100**2 * effect * effect)
    n = math.ceil(exact)
    return Draft(
        {"sd": sd, "effect": effect},
        "n per arm = ⌈2·(1.96 + 0.84)²·σ²/Δ²⌉ with the z values the question states",
        Answer("number", float(n), rel=0.01, unit="blocks"),
        lambda L: [
            t(
                L,
                f"PnL per block has a standard deviation of {sd} USD in each arm. You want to "
                f"detect a true difference of {effect} USD per block with a two-sided test at "
                "the 5% level and 80% power. Using n per arm = 2·(z₀.₉₇₅ + z₀.₈₀)²·σ² / Δ² "
                "with z₀.₉₇₅ = 1.96 and z₀.₈₀ = 0.84, how many blocks does each arm need? "
                "Round up.",
                f"Lãi lỗ mỗi khối có độ lệch chuẩn {sd} USD ở mỗi nhóm. Bạn muốn phát hiện "
                f"chênh lệch thật {effect} USD mỗi khối bằng kiểm định hai phía mức 5% và lực "
                "kiểm định 80%. Dùng n mỗi nhóm = 2·(z₀,₉₇₅ + z₀,₈₀)²·σ² / Δ² với z₀,₉₇₅ = 1,96 "
                "và z₀,₈₀ = 0,84, mỗi nhóm cần bao nhiêu khối? Làm tròn lên.",
            ),
        ],
        lambda L: [
            f"(1,96 + 0,84)² = {num(2.8**2, L, 4)}."
            if L == "vi"
            else f"(1.96 + 0.84)² = {num(2.8**2, L, 4)}.",
            f"n = 2 × {num(2.8**2, L, 4)} × {sd}² / {effect}² = "
            f"{num(float(exact), L, 2)} → {whole(n, L)}.",
        ],
        lambda L: t(L, f"{whole(n, L)} blocks", f"{whole(n, L)} khối"),
    )


# ------------------------------------------------------------------------------ concepts


@register("concept_strict_loose", "hft_engineering", 1, "Which problems to get exactly right first")
def _strict_loose(rng) -> Draft:
    return _choice(
        rng,
        "strict_loose",
        lambda L: t(
            L,
            "A practitioner of high-frequency market making says some problems are 'strict' "
            "(must be right from the start) and others 'loose' (an 80/20 solution is enough "
            "at first). Which list contains only loose problems?",
            "Một người làm tạo lập thị trường tần suất cao nói có bài toán 'chặt' (phải đúng "
            "ngay từ đầu) và bài toán 'lỏng' (lúc đầu giải 80/20 là đủ). Danh sách nào chỉ gồm "
            "các bài toán lỏng?",
        ),
        lambda L: t(
            L,
            "Inventory management, sizing and hedging.",
            "Quản lý tồn kho, định cỡ lệnh và phòng ngừa rủi ro.",
        ),
        [
            lambda L: t(
                L,
                "The model, the strategy and latency.",
                "Mô hình, chiến lược và độ trễ.",
            ),
            lambda L: t(
                L,
                "Latency, inventory management and sizing.",
                "Độ trễ, quản lý tồn kho và định cỡ lệnh.",
            ),
            lambda L: t(
                L,
                "The strategy, hedging and the model.",
                "Chiến lược, phòng ngừa rủi ro và mô hình.",
            ),
        ],
        lambda L: t(
            L,
            "Model, strategy and latency form the first, strict problem class; inventory "
            "management, sizing and hedging can be 80/20 at the beginning.",
            "Mô hình, chiến lược và độ trễ là nhóm bài toán chặt đầu tiên; quản lý tồn kho, "
            "định cỡ lệnh và phòng ngừa rủi ro có thể giải 80/20 lúc đầu.",
        ),
    )


@register("concept_timestamp", "hft_engineering", 1, "Which timestamp measures feed latency")
def _timestamp(rng) -> Draft:
    return _choice(
        rng,
        "timestamp",
        lambda L: t(
            L,
            "An exchange message carries several time fields. Which one should you subtract "
            "from your receive time to study feed latency?",
            "Một thông điệp của sàn có nhiều trường thời gian. Nên lấy thời điểm nhận của bạn "
            "trừ trường nào để nghiên cứu độ trễ nguồn dữ liệu?",
        ),
        lambda L: t(
            L,
            "The one that corresponds to matching-engine time.",
            "Trường tương ứng với thời gian của máy khớp lệnh.",
        ),
        [
            lambda L: t(
                L,
                "The edge-server time, because it is closest to your connection.",
                "Thời gian của máy chủ biên, vì nó gần kết nối của bạn nhất.",
            ),
            lambda L: t(
                L,
                "Your own send time of the previous request.",
                "Thời điểm gửi của yêu cầu trước đó của chính bạn.",
            ),
            lambda L: t(
                L,
                "Any of them: all time fields measure the same instant.",
                "Trường nào cũng được: mọi trường thời gian đều đo cùng một thời điểm.",
            ),
        ],
        lambda L: t(
            L,
            "The matching-engine time is the economic time of the event; the other fields are "
            "edge-server times that add noise. Your clock offset still has to be checked.",
            "Thời gian của máy khớp lệnh là thời điểm kinh tế của sự kiện; các trường khác là "
            "thời gian máy chủ biên, thêm nhiễu. Vẫn phải kiểm tra độ lệch đồng hồ của bạn.",
        ),
    )


@register("concept_ab_vs_sim", "hft_engineering", 2, "When a live A/B test beats a simulation")
def _ab_vs_sim(rng) -> Draft:
    return _choice(
        rng,
        "ab_vs_sim",
        lambda L: t(
            L,
            "You change a quoting parameter of a live market maker. For which question is a "
            "historical simulation least able to answer, so that a controlled live test is "
            "needed?",
            "Bạn đổi một tham số báo giá của một nhà tạo lập thị trường đang chạy thật. Câu hỏi "
            "nào mô phỏng lịch sử trả lời kém nhất, nên cần thử nghiệm trực tiếp có đối chứng?",
        ),
        lambda L: t(
            L,
            "How your own orders move the market, your market impact.",
            "Lệnh của chính bạn làm thị trường dịch chuyển ra sao: tác động thị trường của bạn.",
        ),
        [
            lambda L: t(
                L,
                "How many more fills a tighter quote would have received (a zeroth-order "
                "volume effect).",
                "Báo giá hẹp hơn sẽ có thêm bao nhiêu lệnh khớp (hiệu ứng bậc không về khối "
                "lượng).",
            ),
            lambda L: t(
                L,
                "Whether a code change leaves the stream of orders unchanged on a recorded day.",
                "Một thay đổi mã có giữ nguyên chuỗi lệnh trên một ngày đã ghi hay không.",
            ),
            lambda L: t(
                L,
                "What the strategy would have earned on last year's data with today's fees.",
                "Chiến lược sẽ lãi bao nhiêu trên dữ liệu năm ngoái với mức phí hôm nay.",
            ),
        ],
        lambda L: t(
            L,
            "Simulation gives fast, low-noise answers to zeroth-order effects such as volume, "
            "but it cannot reproduce how your own orders change the market; a live test "
            "includes that impact.",
            "Mô phỏng cho câu trả lời nhanh, ít nhiễu về các hiệu ứng bậc không như khối "
            "lượng, nhưng không tái hiện được lệnh của bạn làm thay đổi thị trường thế nào; "
            "thử nghiệm trực tiếp đã gồm tác động đó.",
        ),
    )
