"""Exercise bank: options, research methods, fund fees, execution (private; see ``tasks``)."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

from vietquant import analytics
from vietquant.derivatives import pricing
from vietquant.fund import accounting
from vietquant.optimal.execution import almgren_chriss
from vietquant.optimal.microprice import weighted_mid
from vietquant.training._bankkit import num, number_key, pct, t, whole
from vietquant.training.tasks import Draft, register


def _option(rng):
    s = round(rng.uniform(20, 150), 1)
    k = round(s * rng.choice([0.9, 0.95, 1.0, 1.05, 1.1]), 1)
    tm = rng.choice([0.25, 0.5, 1.0])
    r = rng.choice([0.03, 0.045, 0.05])
    sig = rng.choice([0.2, 0.25, 0.3, 0.35, 0.4])
    return s, k, tm, r, sig


def _otext(L, s, k, tm, r, sig):
    return t(
        L,
        f"spot {num(s, L, 1)}, strike {num(k, L, 1)}, {num(tm, L, 2)} years to expiry, "
        f"risk-free rate {pct(r, L, 1)}, volatility {pct(sig, L, 0)}, no dividends",
        f"giá giao ngay {num(s, L, 1)}, giá thực hiện {num(k, L, 1)}, thời gian đáo hạn "
        f"{num(tm, L, 2)} năm, lãi suất phi rủi ro {pct(r, L, 1)}, độ biến động "
        f"{pct(sig, L, 0)}, không cổ tức",
    )


def _d1d2(s, k, tm, r, sig):
    d1 = (math.log(s / k) + (r + sig * sig / 2) * tm) / (sig * math.sqrt(tm))
    return d1, d1 - sig * math.sqrt(tm)


def _bs(kind: pricing.Kind):
    def draft(rng) -> Draft:
        s, k, tm, r, sig = _option(rng)
        price = pricing.bs_price(s, k, tm, r, sig, kind=kind)
        d1, d2 = _d1d2(s, k, tm, r, sig)
        label = {"call": ("call", "quyền chọn mua"), "put": ("put", "quyền chọn bán")}[kind]
        return Draft(
            {"s": s, "k": k, "t": tm, "r": r, "sigma": sig, "kind": kind},
            "vietquant.derivatives.pricing.bs_price",
            number_key(price, 2),
            lambda L: [
                t(
                    L,
                    f"Price a European {label[0]} with Black–Scholes: "
                    f"{_otext(L, s, k, tm, r, sig)}.",
                    f"Định giá {label[1]} kiểu châu Âu theo Black–Scholes: "
                    f"{_otext(L, s, k, tm, r, sig)}.",
                ),
                t(
                    L,
                    f"Black–Scholes value of a {label[0]} option ({_otext(L, s, k, tm, r, sig)})?",
                    f"Giá trị Black–Scholes của {label[1]} ({_otext(L, s, k, tm, r, sig)})?",
                ),
            ],
            lambda L: [
                f"d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T) = {num(d1, L, 4)}.",
                f"d2 = d1 − σ√T = {num(d2, L, 4)}.",
                (
                    "C = S·N(d1) − K·e^(−rT)·N(d2)"
                    if kind == "call"
                    else "P = K·e^(−rT)·N(−d2) − S·N(−d1)"
                )
                + f" = {num(price, L, 4)}.",
            ],
            lambda L: num(price, L),
        )

    return draft


register("bs_call_price", "derivatives", 2, "Black–Scholes call price")(_bs("call"))
register("bs_put_price", "derivatives", 2, "Black–Scholes put price")(_bs("put"))


@register("bs_delta", "derivatives", 2, "Black–Scholes call delta")
def _delta(rng) -> Draft:
    s, k, tm, r, sig = _option(rng)
    delta = pricing.bs_delta(s, k, tm, r, sig)
    d1, _ = _d1d2(s, k, tm, r, sig)
    return Draft(
        {"s": s, "k": k, "t": tm, "r": r, "sigma": sig},
        "vietquant.derivatives.pricing.bs_delta",
        number_key(delta, 3),
        lambda L: [
            t(
                L,
                f"Compute the Black–Scholes delta of a European call: "
                f"{_otext(L, s, k, tm, r, sig)}. Three decimals.",
                f"Tính delta Black–Scholes của quyền chọn mua châu Âu: "
                f"{_otext(L, s, k, tm, r, sig)}. Ba chữ số thập phân.",
            ),
            t(
                L,
                f"Call delta ({_otext(L, s, k, tm, r, sig)})?",
                f"Delta của quyền chọn mua ({_otext(L, s, k, tm, r, sig)})?",
            ),
        ],
        lambda L: [f"d1 = {num(d1, L, 4)}.", f"Δ = N(d1) = {num(delta, L, 4)}."],
        lambda L: num(delta, L, 3),
    )


@register("put_call_parity", "derivatives", 1, "Put price from a call by parity")
def _parity(rng) -> Draft:
    s, k, tm, r, sig = _option(rng)
    call = round(pricing.bs_price(s, k, tm, r, sig), 2)
    put = call - s + k * math.exp(-r * tm)
    return Draft(
        {"s": s, "k": k, "t": tm, "r": r, "call": call},
        "put-call parity C − P = S − K·e^(−rT)",
        number_key(put, 2),
        lambda L: [
            t(
                L,
                f"A European call trades at {num(call, L)}. Spot {num(s, L, 1)}, strike "
                f"{num(k, L, 1)}, {num(tm, L, 2)} years, rate {pct(r, L, 1)}, no dividends. "
                "What put price does put–call parity imply?",
                f"Quyền chọn mua châu Âu có giá {num(call, L)}. Giá giao ngay {num(s, L, 1)}, "
                f"giá thực hiện {num(k, L, 1)}, {num(tm, L, 2)} năm, lãi suất {pct(r, L, 1)}, "
                "không cổ tức. Theo ngang giá quyền chọn, giá quyền chọn bán là bao nhiêu?",
            ),
            t(
                L,
                f"Use put–call parity: C = {num(call, L)}, S = {num(s, L, 1)}, "
                f"K = {num(k, L, 1)}, T = {num(tm, L, 2)}, r = {pct(r, L, 1)}. Find P.",
                f"Dùng ngang giá quyền chọn: C = {num(call, L)}, S = {num(s, L, 1)}, "
                f"K = {num(k, L, 1)}, T = {num(tm, L, 2)}, r = {pct(r, L, 1)}. Tìm P.",
            ),
        ],
        lambda L: [
            "P = C − S + K·e^(−rT).",
            f"K·e^(−rT) = {num(k * math.exp(-r * tm), L, 4)}.",
            f"P = {num(put, L, 4)}.",
        ],
        lambda L: num(put, L),
    )


@register("implied_volatility", "derivatives", 3, "Implied volatility from a call price")
def _iv(rng) -> Draft:
    s, k, tm, r, sig = _option(rng)
    price = round(pricing.bs_price(s, k, tm, r, sig), 4)
    iv = pricing.implied_vol(price, s, k, tm, r)
    return Draft(
        {"s": s, "k": k, "t": tm, "r": r, "price": price},
        "vietquant.derivatives.pricing.implied_vol",
        number_key(iv, 1, percent=True),
        lambda L: [
            t(
                L,
                f"A European call costs {num(price, L, 4)}; spot {num(s, L, 1)}, strike "
                f"{num(k, L, 1)}, {num(tm, L, 2)} years, rate {pct(r, L, 1)}, no dividends. "
                "What is its Black–Scholes implied volatility?",
                f"Quyền chọn mua châu Âu giá {num(price, L, 4)}; giá giao ngay {num(s, L, 1)}, "
                f"giá thực hiện {num(k, L, 1)}, {num(tm, L, 2)} năm, lãi suất {pct(r, L, 1)}, "
                "không cổ tức. Độ biến động ngụ ý theo Black–Scholes là bao nhiêu?",
            ),
            t(
                L,
                f"Back out σ from the call price {num(price, L, 4)} (S = {num(s, L, 1)}, "
                f"K = {num(k, L, 1)}, T = {num(tm, L, 2)}, r = {pct(r, L, 1)}).",
                f"Suy ra σ từ giá quyền chọn mua {num(price, L, 4)} (S = {num(s, L, 1)}, "
                f"K = {num(k, L, 1)}, T = {num(tm, L, 2)}, r = {pct(r, L, 1)}).",
            ),
        ],
        lambda L: [
            t(
                L,
                "Solve BS(σ) = price; the price increases with σ, so a bracketed Newton "
                "search converges.",
                "Giải BS(σ) = giá; giá tăng theo σ nên phương pháp Newton có khoảng chặn hội tụ.",
            ),
            f"σ = {pct(iv, L, 3)}.",
        ],
        lambda L: pct(iv, L, 1),
    )


@register("deflated_sharpe", "research_methods", 3, "Deflated Sharpe ratio after N trials")
def _dsr(rng) -> Draft:
    sr = round(rng.uniform(0.05, 0.15), 3)
    n_obs = rng.choice([252, 504, 756, 1260])
    trials = rng.choice([1, 5, 20, 100, 500])
    var = round(rng.uniform(0.0005, 0.004), 4)
    dsr = analytics.deflated_sharpe_ratio(sr, n_obs, 0.0, 3.0, trials, var)
    assert dsr is not None  # normal moments and n_obs > 1 define the PSR
    bench = analytics.expected_max_sharpe(trials, var)
    return Draft(
        {"sr": sr, "n_obs": n_obs, "trials": trials, "sr_variance": var},
        "vietquant.analytics.deflated_sharpe_ratio",
        number_key(dsr, 3),
        lambda L: [
            t(
                L,
                f"The best of {trials} backtests has a daily Sharpe of {num(sr, L, 3)} over "
                f"{whole(n_obs, L)} days (normal returns: skew 0, kurtosis 3). The variance of "
                f"Sharpe across trials is {num(var, L, 4)}. What is the deflated Sharpe ratio?",
                f"Backtest tốt nhất trong {trials} lần thử có Sharpe ngày {num(sr, L, 3)} trên "
                f"{whole(n_obs, L)} ngày (lợi suất chuẩn: skew 0, kurtosis 3). Phương sai Sharpe "
                f"giữa các lần thử là {num(var, L, 4)}. Hệ số Sharpe giảm phát (DSR) là bao nhiêu?",
            ),
            t(
                L,
                f"Compute DSR for SR = {num(sr, L, 3)} (per day), T = {whole(n_obs, L)}, "
                f"N = {trials} trials, Var(SR) = {num(var, L, 4)}, Gaussian returns.",
                f"Tính DSR với SR = {num(sr, L, 3)} (theo ngày), T = {whole(n_obs, L)}, "
                f"N = {trials} lần thử, Var(SR) = {num(var, L, 4)}, lợi suất chuẩn.",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Expected maximum Sharpe of {trials} unskilled trials: {num(bench, L, 4)}.",
                f"Sharpe tối đa kỳ vọng của {trials} lần thử không có kỹ năng: {num(bench, L, 4)}.",
            ),
            t(
                L,
                "DSR = PSR against that benchmark: Φ((SR − SR*)√(T − 1) / √(1 − γ3·SR + "
                "(γ4 − 1)/4·SR²)).",
                "DSR = PSR so với ngưỡng đó: Φ((SR − SR*)√(T − 1) / √(1 − γ3·SR + "
                "(γ4 − 1)/4·SR²)).",
            ),
            f"DSR = {num(dsr, L, 4)}.",
        ],
        lambda L: num(dsr, L, 3),
    )


#: The approximation of the expected maximum that the minimum backtest length uses (Bailey,
#: Borwein, López de Prado and Zhu 2014); the exact expectation gives other years.
_EMAX = {
    "en": " Use E[max of N standard normals] ≈ (1 − γ)Φ⁻¹(1 − 1/N) + γΦ⁻¹(1 − 1/(N·e)), "
    "γ ≈ 0.5772.",
    "vi": " Dùng xấp xỉ E[max của N biến chuẩn tắc] ≈ (1 − γ)Φ⁻¹(1 − 1/N) + "
    "γΦ⁻¹(1 − 1/(N·e)), γ ≈ 0,5772.",
}


@register("min_backtest_length", "research_methods", 2, "Minimum backtest length in years")
def _minbtl(rng) -> Draft:
    n = rng.choice([10, 45, 100, 250, 1000])
    target = rng.choice([0.5, 0.75, 1.0, 1.5])
    years = analytics.min_backtest_length(n, target)
    assert years is not None  # every drawn target Sharpe is positive
    emax = analytics.expected_max_sharpe(n, 1.0)
    return Draft(
        {"trials": n, "target": target},
        "vietquant.analytics.min_backtest_length",
        number_key(years, 2, unit="years"),
        lambda L: [
            t(
                L,
                f"You tried {n} strategy variants. How many years of data are needed so that "
                f"the best unskilled variant is not expected to reach an annual Sharpe of "
                f"{num(target, L, 2)}?{_EMAX[L]}",
                f"Bạn đã thử {n} biến thể chiến lược. Cần bao nhiêu năm dữ liệu để biến thể tốt "
                f"nhất không có kỹ năng không được kỳ vọng đạt Sharpe năm {num(target, L, 2)}?"
                f"{_EMAX[L]}",
            ),
            t(
                L,
                f"Minimum backtest length, in years, for N = {n} trials and target Sharpe "
                f"{num(target, L, 2)}?{_EMAX[L]}",
                f"Độ dài backtest tối thiểu (năm) với N = {n} lần thử và Sharpe mục tiêu "
                f"{num(target, L, 2)}?{_EMAX[L]}",
            ),
        ],
        lambda L: [
            t(
                L,
                f"E[max of {n} standard normals] ≈ {num(emax, L, 4)}.",
                f"E[max của {n} biến chuẩn tắc] ≈ {num(emax, L, 4)}.",
            ),
            f"MinBTL = ({num(emax, L, 4)} / {num(target, L, 2)})² = {num(years, L, 4)}.",
        ],
        lambda L: t(L, f"{num(years, L)} years", f"{num(years, L)} năm"),
    )


@register("management_fee", "fund", 1, "Management fee accrual (ACT/365)")
def _mgmt(rng) -> Draft:
    base = rng.randrange(50, 2000) * 1_000_000
    rate = rng.choice(["0.01", "0.015", "0.02"])
    start = date(2026, rng.randrange(1, 7), 1)
    end = date(2026, rng.randrange(7, 13), 28)
    terms = accounting.FeeTerms(management_rate=Decimal(rate))
    fee = float(accounting.management_fee(Decimal(base), terms, start, end))
    days = (end - start).days
    return Draft(
        {"base": base, "rate": rate, "start": start.isoformat(), "end": end.isoformat()},
        "vietquant.fund.accounting.management_fee",
        number_key(fee, 2),
        lambda L: [
            t(
                L,
                f"A fund with GAV {whole(base, L)} USD charges a {pct(float(rate), L, 1)} "
                f"annual management fee, ACT/365. What fee accrues from {start} to {end}?",
                f"Một quỹ có GAV {whole(base, L)} USD thu phí quản lý "
                f"{pct(float(rate), L, 1)}/năm, quy ước ACT/365. Phí tích lũy từ {start} đến "
                f"{end} là bao nhiêu?",
            ),
            t(
                L,
                f"Management fee on {whole(base, L)} USD at {pct(float(rate), L, 1)} per year "
                f"for the period ({start}, {end}], ACT/365?",
                f"Phí quản lý trên {whole(base, L)} USD với mức {pct(float(rate), L, 1)}/năm cho "
                f"giai đoạn ({start}, {end}], ACT/365?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Days = {days}; year fraction = {days}/365 = {num(days / 365, L, 6)}.",
                f"Số ngày = {days}; phần năm = {days}/365 = {num(days / 365, L, 6)}.",
            ),
            f"{whole(base, L)} × {num(float(rate), L, 3)} × {num(days / 365, L, 6)} = "
            f"{num(fee, L)} USD.",
        ],
        lambda L: f"{num(fee, L)} USD",
    )


@register("performance_fee", "fund", 2, "Performance fee with high-water mark and hard hurdle")
def _perf(rng) -> Draft:
    hwm = round(rng.uniform(95, 130), 2)
    nav = round(hwm * rng.uniform(0.98, 1.25), 2)
    rate = "0.2"
    hurdle_rate = rng.choice(["0.05", "0.08"])
    terms = accounting.FeeTerms(
        performance_rate=Decimal(rate), hurdle_kind="hard", hurdle_rate=Decimal(hurdle_rate)
    )
    start, end = date(2026, 1, 1), date(2027, 1, 1)
    level = accounting.hurdle_level(Decimal(str(hwm)), terms, start, end)
    fee = float(accounting.performance_fee(Decimal(str(nav)), Decimal(str(hwm)), terms, level))
    return Draft(
        {"hwm": hwm, "nav": nav, "hurdle": hurdle_rate},
        "vietquant.fund.accounting.performance_fee",
        number_key(fee, 4),
        lambda L: [
            t(
                L,
                f"Per-share NAV {num(nav, L)}, high-water mark {num(hwm, L)}, performance fee "
                f"20% above a hard hurdle of {pct(float(hurdle_rate), L, 0)} for the year "
                "(simple, ACT/365, 365 days). What fee per share is due?",
                f"NAV mỗi chứng chỉ {num(nav, L)}, đỉnh cao nhất (HWM) {num(hwm, L)}, phí thưởng "
                f"20% trên ngưỡng cứng {pct(float(hurdle_rate), L, 0)} của năm (lãi đơn, "
                "ACT/365, 365 ngày). Phí mỗi chứng chỉ là bao nhiêu?",
            ),
            t(
                L,
                f"HWM {num(hwm, L)}, NAV {num(nav, L)}, 20% incentive fee, hard hurdle "
                f"{pct(float(hurdle_rate), L, 0)} over one year. Fee per share?",
                f"HWM {num(hwm, L)}, NAV {num(nav, L)}, phí thưởng 20%, ngưỡng cứng "
                f"{pct(float(hurdle_rate), L, 0)} trong một năm. Phí mỗi chứng chỉ?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Hurdle level = HWM × (1 + rate) = {num(float(level), L, 4)}.",
                f"Mức ngưỡng = HWM × (1 + lãi suất) = {num(float(level), L, 4)}.",
            ),
            t(
                L,
                f"Fee = 20% × max(0, NAV − hurdle level) = {num(fee, L, 4)}.",
                f"Phí = 20% × max(0, NAV − mức ngưỡng) = {num(fee, L, 4)}.",
            ),
        ],
        lambda L: num(fee, L, 4),
    )


@register("weighted_mid", "microstructure", 1, "Size-weighted mid price")
def _wmid(rng) -> Draft:
    bid = rng.randrange(20_000, 60_000, 50)
    ask = bid + 50 * rng.randrange(1, 4)
    bs, as_ = rng.randrange(1, 300) * 100, rng.randrange(1, 300) * 100
    mid = weighted_mid(bid, ask, bs, as_)
    imb = bs / (bs + as_)
    return Draft(
        {"bid": bid, "ask": ask, "bid_size": bs, "ask_size": as_},
        "vietquant.optimal.microprice.weighted_mid",
        number_key(mid, 1),
        lambda L: [
            t(
                L,
                f"Best bid {whole(bid, L)} for {whole(bs, L)} shares, best ask {whole(ask, L)} "
                f"for {whole(as_, L)} shares. What is the size-weighted mid price "
                "I·ask + (1 − I)·bid, with I the bid size over the total size at the touch?",
                f"Giá mua tốt nhất {whole(bid, L)} với {whole(bs, L)} cổ phiếu, giá bán tốt nhất "
                f"{whole(ask, L)} với {whole(as_, L)} cổ phiếu. Giá giữa có trọng số khối lượng "
                "I·ask + (1 − I)·bid, với I là khối lượng bên mua chia cho tổng khối lượng ở hai "
                "giá tốt nhất, là bao nhiêu?",
            ),
            t(
                L,
                f"Compute I·ask + (1 − I)·bid with I = bid size share: bid {whole(bid, L)} × "
                f"{whole(bs, L)}, ask {whole(ask, L)} × {whole(as_, L)}.",
                f"Tính I·ask + (1 − I)·bid với I là tỷ trọng khối lượng bên mua: bid "
                f"{whole(bid, L)} × {whole(bs, L)}, ask {whole(ask, L)} × {whole(as_, L)}.",
            ),
        ],
        lambda L: [
            f"I = {whole(bs, L)} / ({whole(bs, L)} + {whole(as_, L)}) = {num(imb, L, 4)}.",
            f"{num(imb, L, 4)} × {whole(ask, L)} + {num(1 - imb, L, 4)} × {whole(bid, L)} = "
            f"{num(mid, L, 2)}.",
        ],
        lambda L: num(mid, L, 1),
    )


@register("almgren_chriss_first", "execution", 3, "First child order of an Almgren–Chriss plan")
def _ac(rng) -> Draft:
    shares = rng.randrange(10, 200) * 1000
    steps = rng.choice([5, 8, 10])
    sigma = round(rng.uniform(0.3, 1.2), 2)
    eta = round(rng.uniform(1e-5, 5e-5), 6)
    lam = rng.choice([0.0, 1e-6, 5e-6, 2e-5])
    sol = almgren_chriss(shares, steps, 1.0, sigma, eta, 0.0, lam)
    first = sol.trades[0]
    return Draft(
        {"shares": shares, "steps": steps, "sigma": sigma, "eta": eta, "risk_aversion": lam},
        "vietquant.optimal.execution.almgren_chriss",
        number_key(first, 0, unit="shares"),
        lambda L: [
            t(
                L,
                f"Sell {whole(shares, L)} shares over one day in {steps} equal intervals with "
                f"Almgren–Chriss: σ = {num(sigma, L, 2)} per √day, temporary impact "
                f"η = {num(eta, L, 6)}, no permanent impact, risk aversion λ = {lam:g}. How many "
                "shares does the first interval trade?",
                f"Bán {whole(shares, L)} cổ phiếu trong một ngày, chia {steps} khoảng đều theo "
                f"Almgren–Chriss: σ = {num(sigma, L, 2)} mỗi √ngày, tác động tạm thời "
                f"η = {num(eta, L, 6)}, không tác động thường trực, hệ số ngại rủi ro λ = {lam:g}. "
                "Khoảng đầu tiên giao dịch bao nhiêu cổ phiếu?",
            ),
            t(
                L,
                f"Almgren–Chriss optimum, X = {whole(shares, L)}, N = {steps}, T = 1, "
                f"σ = {num(sigma, L, 2)}, η = {num(eta, L, 6)}, γ = 0, λ = {lam:g}: first trade?",
                f"Lời giải Almgren–Chriss, X = {whole(shares, L)}, N = {steps}, T = 1, "
                f"σ = {num(sigma, L, 2)}, η = {num(eta, L, 6)}, γ = 0, λ = {lam:g}: lệnh đầu?",
            ),
        ],
        lambda L: [
            f"τ = 1/{steps}; κ = {num(sol.kappa, L, 4)}.",
            t(
                L,
                "Holdings x_j = X·sinh(κ(T − t_j)) / sinh(κT); the first trade is x_0 − x_1 "
                "(λ = 0 gives TWAP).",
                "Vị thế x_j = X·sinh(κ(T − t_j)) / sinh(κT); lệnh đầu là x_0 − x_1 (λ = 0 cho "
                "TWAP).",
            ),
            t(
                L,
                f"First trade = {num(first, L, 1)} shares.",
                f"Lệnh đầu = {num(first, L, 1)} cổ phiếu.",
            ),
        ],
        lambda L: t(L, f"{whole(first, L)} shares", f"{whole(first, L)} cổ phiếu"),
    )
