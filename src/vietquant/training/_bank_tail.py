"""Exercise bank: tail risk, beta, correlation and active risk (private; see ``tasks``)."""

from __future__ import annotations

import math
from statistics import NormalDist

from vietquant import analytics
from vietquant.portfolio import risk as prisk
from vietquant.training._bankkit import num, number_key, pct, pct_list, returns, t, vnd
from vietquant.training.tasks import Draft, register


@register("historical_var", "risk", 2, "Historical VaR (k-th smallest loss convention)")
def _hvar(rng) -> Draft:
    rs = returns(rng, 20, 0.0005, 0.02)
    var = prisk.historical_var(rs, 0.95)
    losses = sorted(-r for r in rs)
    k = math.ceil(0.95 * 20 - 1e-12)
    return Draft(
        {"returns": rs, "level": 0.95},
        "vietquant.portfolio.risk.historical_var",
        number_key(var, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Twenty daily returns: {pct_list(rs, L)}. Compute the 95% historical VaR as "
                "a positive loss, taking the ceil(0.95 × T)-th smallest loss.",
                f"Hai mươi lợi suất ngày: {pct_list(rs, L)}. Tính VaR lịch sử 95% dưới dạng mức "
                "lỗ dương, lấy mức lỗ nhỏ thứ ceil(0,95 × T).",
            ),
            t(
                L,
                f"Using the order-statistic convention (k = ceil(0.95 T)), what is the 95% "
                f"one-day VaR of: {pct_list(rs, L)}?",
                f"Theo quy ước thống kê thứ tự (k = ceil(0,95 T)), VaR 1 ngày mức 95% của chuỗi "
                f"sau là bao nhiêu: {pct_list(rs, L)}?",
            ),
        ],
        lambda L: [
            t(L, "Losses are −r; sort them ascending.", "Mức lỗ là −r; sắp xếp tăng dần."),
            f"k = ceil(0,95 × 20) = {k}." if L == "vi" else f"k = ceil(0.95 × 20) = {k}.",
            t(
                L,
                f"The {k}th smallest loss is {pct(losses[k - 1], L, 4)}.",
                f"Mức lỗ nhỏ thứ {k} là {pct(losses[k - 1], L, 4)}.",
            ),
        ],
        lambda L: pct(var, L),
    )


@register("historical_cvar", "risk", 2, "Historical expected shortfall at 90%")
def _hcvar(rng) -> Draft:
    rs = returns(rng, 20, 0.0005, 0.02)
    es = prisk.historical_cvar(rs, 0.90)
    worst = sorted((-r for r in rs), reverse=True)[:2]
    return Draft(
        {"returns": rs, "level": 0.9},
        "vietquant.portfolio.risk.historical_cvar",
        number_key(es, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Daily returns (20): {pct_list(rs, L)}. Compute the 90% historical expected "
                "shortfall (mean of the worst 10% of losses).",
                f"Lợi suất ngày (20 quan sát): {pct_list(rs, L)}. Tính expected shortfall lịch sử "
                "90% (trung bình 10% mức lỗ tệ nhất).",
            ),
            t(
                L,
                f"What is the 90% CVaR (the mean of the worst 10% of losses), as a positive loss, "
                f"of {pct_list(rs, L)}?",
                f"CVaR 90% (trung bình 10% mức lỗ tệ nhất), dưới dạng mức lỗ dương, của chuỗi "
                f"{pct_list(rs, L)} là bao nhiêu?",
            ),
        ],
        lambda L: [
            t(
                L,
                "10% of 20 observations = 2 worst losses.",
                "10% của 20 quan sát = 2 mức lỗ tệ nhất.",
            ),
            t(
                L,
                f"Worst losses: {pct(worst[0], L, 4)} and {pct(worst[1], L, 4)}.",
                f"Hai mức lỗ tệ nhất: {pct(worst[0], L, 4)} và {pct(worst[1], L, 4)}.",
            ),
            t(L, f"Mean = {pct(es, L, 4)}.", f"Trung bình = {pct(es, L, 4)}."),
        ],
        lambda L: pct(es, L),
    )


@register("parametric_var_vnd", "risk", 2, "Normal VaR of a VND position over h days")
def _pvar(rng) -> Draft:
    value = rng.randrange(1, 50) * 100_000_000
    sigma = round(rng.uniform(0.01, 0.035), 4)
    h = rng.choice([1, 5, 10])
    level = rng.choice([0.95, 0.99])
    frac = prisk.parametric_var([1.0], [[sigma * sigma]], level=level, horizon=h)
    loss = frac * value
    z = NormalDist().inv_cdf(level)
    return Draft(
        {"value": value, "sigma": sigma, "h": h, "level": level},
        "vietquant.portfolio.risk.parametric_var",
        number_key(loss, 0, unit="VND"),
        lambda L: [
            t(
                L,
                f"A position worth {vnd(value, L)} has daily volatility {pct(sigma, L)} and "
                f"zero mean. What is its {pct(level, L, 0)} {h}-day normal VaR in VND?",
                f"Một vị thế trị giá {vnd(value, L)} có độ biến động ngày {pct(sigma, L)} và kỳ "
                f"vọng bằng 0. VaR chuẩn {pct(level, L, 0)} trong {h} ngày là bao nhiêu đồng?",
            ),
            t(
                L,
                f"Compute the parametric (Gaussian) VaR at {pct(level, L, 0)} over {h} days "
                f"for {vnd(value, L)} with σ = {pct(sigma, L)} per day.",
                f"Tính VaR tham số (phân phối chuẩn) mức {pct(level, L, 0)} trong {h} ngày cho "
                f"{vnd(value, L)} với σ = {pct(sigma, L)} mỗi ngày.",
            ),
        ],
        lambda L: [
            f"z = {num(z, L, 4)}.",
            f"VaR = z × σ × √h = {num(z, L, 4)} × {pct(sigma, L)} × √{h} = {pct(frac, L, 4)}.",
            f"{pct(frac, L, 4)} × {vnd(value, L)} = {vnd(round(loss), L)}.",
        ],
        lambda L: vnd(round(loss), L),
    )


def _paired(rng, n):
    b = returns(rng, n, 0.0005, 0.015)
    beta = rng.uniform(0.5, 1.6)
    a = [round(beta * x + rng.gauss(0, 0.006), 4) for x in b]
    return a, b


@register("beta", "risk", 2, "OLS beta of a stock on its benchmark")
def _beta(rng) -> Draft:
    a, b = _paired(rng, 8)
    fit = analytics.beta_alpha(a, b)
    assert fit is not None  # eight drawn benchmark returns vary
    beta = fit[0]
    mb, ma = sum(b) / 8, sum(a) / 8
    cov = sum((x - mb) * (y - ma) for x, y in zip(b, a, strict=True))
    var = sum((x - mb) ** 2 for x in b)
    return Draft(
        {"stock": a, "benchmark": b},
        "vietquant.analytics.beta_alpha",
        number_key(beta, 2),
        lambda L: [
            t(
                L,
                f"Stock returns: {pct_list(a, L)}. Benchmark returns: {pct_list(b, L)}. "
                "Estimate the OLS beta.",
                f"Lợi suất cổ phiếu: {pct_list(a, L)}. Lợi suất chỉ số: {pct_list(b, L)}. Ước "
                "lượng beta theo OLS.",
            ),
            t(
                L,
                f"What is the beta of returns {pct_list(a, L)} against the index returns "
                f"{pct_list(b, L)}?",
                f"Beta của chuỗi {pct_list(a, L)} so với chỉ số {pct_list(b, L)} là bao nhiêu?",
            ),
        ],
        lambda L: [
            "β = Σ(b − b̄)(a − ā) / Σ(b − b̄)².",
            t(
                L,
                f"Σ cross products = {num(cov, L, 8)}; Σ squares = {num(var, L, 8)}.",
                f"Σ tích chéo = {num(cov, L, 8)}; Σ bình phương = {num(var, L, 8)}.",
            ),
            f"β = {num(cov / var, L, 4)}.",
        ],
        lambda L: num(beta, L),
    )


@register("correlation", "statistics", 1, "Pearson correlation of two return series")
def _corr(rng) -> Draft:
    a, b = _paired(rng, 8)
    _, m = analytics.correlation_matrix({"a": a, "b": b})
    rho = m[0][1]
    assert rho is not None  # both drawn series vary
    return Draft(
        {"a": a, "b": b},
        "vietquant.analytics.correlation_matrix",
        number_key(rho, 2),
        lambda L: [
            t(
                L,
                f"Series A: {pct_list(a, L)}. Series B: {pct_list(b, L)}. Compute their "
                "Pearson correlation.",
                f"Chuỗi A: {pct_list(a, L)}. Chuỗi B: {pct_list(b, L)}. Tính hệ số tương quan "
                "Pearson.",
            ),
            t(
                L,
                f"Correlation between {pct_list(a, L)} and {pct_list(b, L)}?",
                f"Tương quan giữa {pct_list(a, L)} và {pct_list(b, L)} là bao nhiêu?",
            ),
        ],
        lambda L: [
            "ρ = Σ(a − ā)(b − b̄) / √(Σ(a − ā)² Σ(b − b̄)²).",
            f"ρ = {num(rho, L, 4)}.",
        ],
        lambda L: num(rho, L),
    )


@register("information_ratio", "risk", 2, "Annualised information ratio (monthly)")
def _ir(rng) -> Draft:
    b = returns(rng, 12, 0.007, 0.04)
    a = [round(x + rng.gauss(0.002, 0.01), 4) for x in b]
    ir = analytics.information_ratio(a, b, periods_per_year=12)
    assert ir is not None  # the active returns carry independent noise, so they vary
    act = [x - y for x, y in zip(a, b, strict=True)]
    m = sum(act) / 12
    sd = math.sqrt(sum((x - m) ** 2 for x in act) / 11)
    return Draft(
        {"fund": a, "benchmark": b},
        "vietquant.analytics.information_ratio",
        number_key(ir, 2),
        lambda L: [
            t(
                L,
                f"Fund monthly returns: {pct_list(a, L)}. Benchmark: {pct_list(b, L)}. "
                "Compute the annualised information ratio (√12 scaling, sample std).",
                f"Lợi suất tháng của quỹ: {pct_list(a, L)}. Chỉ số tham chiếu: {pct_list(b, L)}. "
                "Tính tỷ số thông tin năm hóa (nhân √12, độ lệch chuẩn mẫu).",
            ),
            t(
                L,
                f"Information ratio of {pct_list(a, L)} versus {pct_list(b, L)} (monthly "
                "returns; annualised with √12, sample standard deviation of the active return)?",
                f"Tỷ số thông tin của {pct_list(a, L)} so với {pct_list(b, L)} (theo tháng; năm "
                "hóa bằng √12, độ lệch chuẩn mẫu của lợi suất chủ động)?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Active returns a − b: mean {pct(m, L, 4)}, std {pct(sd, L, 4)}.",
                f"Lợi suất chủ động a − b: trung bình {pct(m, L, 4)}, độ lệch chuẩn "
                f"{pct(sd, L, 4)}.",
            ),
            f"IR = {num(m, L, 6)} / {num(sd, L, 6)} × √12 = {num(ir, L, 4)}.",
        ],
        lambda L: num(ir, L),
    )
