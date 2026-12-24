"""Exercise bank: sizing and portfolio construction (private; see ``tasks``)."""

from __future__ import annotations

from vietquant import analytics
from vietquant.fund import sizing
from vietquant.portfolio import risk as prisk
from vietquant.portfolio.optimize import minimum_variance, risk_parity
from vietquant.training._bankkit import num, number_key, pct, pct_list, returns, t, vnd
from vietquant.training.tasks import Draft, register


@register("kelly_discrete", "sizing", 2, "Discrete Kelly fraction from trade returns")
def _kelly(rng) -> Draft:
    # a 0.00% trade is neither a win nor a loss: the question would have to say how p counts it
    while True:
        rs = returns(rng, 10, 0.004, 0.03)
        k = analytics.kelly_criterion(rs)
        if k is not None and 0.0 not in rs:
            break
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r < 0]
    p = len(wins) / len(rs)
    b = analytics.payoff_ratio(rs)
    assert b is not None  # a defined Kelly fraction needs a win and a loss
    return Draft(
        {"returns": rs},
        "vietquant.analytics.kelly_criterion",
        number_key(k, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Trade returns: {pct_list(rs, L)}. Compute the discrete Kelly fraction "
                "p − (1 − p) / b, with p the share of winning trades and b the average win over "
                "the absolute average loss.",
                f"Lợi suất các lệnh: {pct_list(rs, L)}. Tính tỷ lệ Kelly rời rạc p − (1 − p) / b, "
                "với p là tỷ lệ lệnh lãi và b là lãi trung bình chia cho trị tuyệt đối lỗ trung "
                "bình.",
            ),
            t(
                L,
                f"What Kelly fraction (discrete form p − (1 − p) / b: p the share of winning "
                f"trades, b the average win over the absolute average loss) do these trade "
                f"outcomes imply: {pct_list(rs, L)}?",
                f"Các kết quả giao dịch sau hàm ý tỷ lệ Kelly (dạng rời rạc p − (1 − p) / b: p là "
                f"tỷ lệ lệnh lãi, b là lãi trung bình chia cho trị tuyệt đối lỗ trung bình) bao "
                f"nhiêu: {pct_list(rs, L)}?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Wins {len(wins)}, losses {len(losses)}: p = {num(p, L, 4)}.",
                f"Số lệnh lãi {len(wins)}, lỗ {len(losses)}: p = {num(p, L, 4)}.",
            ),
            f"b = {num(b, L, 4)}.",
            f"Kelly = {num(p, L, 4)} − {num(1 - p, L, 4)} / {num(b, L, 4)} = {pct(k, L, 4)}.",
        ],
        lambda L: pct(k, L),
    )


@register("kelly_leverage", "sizing", 1, "Continuous (fractional) Kelly leverage")
def _kelly_cont(rng) -> Draft:
    mu = round(rng.uniform(0.02, 0.12), 3)
    sigma = round(rng.uniform(0.12, 0.35), 2)
    c = rng.choice([1.0, 0.5, 0.25])
    lev = sizing.kelly_fraction(mu, sigma, fraction=c)
    return Draft(
        {"mu": mu, "sigma": sigma, "fraction": c},
        "vietquant.fund.sizing.kelly_fraction",
        number_key(lev, 2),
        lambda L: [
            t(
                L,
                f"A strategy has annual excess return {pct(mu, L, 1)} and annual volatility "
                f"{pct(sigma, L, 0)}. What leverage does {num(c, L, 2)} × Kelly give?",
                f"Một chiến lược có lợi suất vượt {pct(mu, L, 1)}/năm và độ biến động "
                f"{pct(sigma, L, 0)}/năm. Đòn bẩy theo {num(c, L, 2)} × Kelly là bao nhiêu?",
            ),
            t(
                L,
                f"Compute c·μ/σ² for μ = {pct(mu, L, 1)}, σ = {pct(sigma, L, 0)}, "
                f"c = {num(c, L, 2)}.",
                f"Tính c·μ/σ² với μ = {pct(mu, L, 1)}, σ = {pct(sigma, L, 0)}, c = {num(c, L, 2)}.",
            ),
        ],
        lambda L: [
            f"σ² = {num(sigma * sigma, L, 4)}.",
            f"{num(c, L, 2)} × {num(mu, L, 3)} / {num(sigma * sigma, L, 4)} = {num(lev, L, 4)}.",
        ],
        lambda L: num(lev, L),
    )


@register("vol_target_size", "sizing", 1, "Position size for a volatility target")
def _vol_target(rng) -> Draft:
    capital = rng.randrange(2, 100) * 100_000_000
    target = rng.choice([0.08, 0.10, 0.12, 0.15])
    vol = round(rng.uniform(0.18, 0.45), 2)
    size = capital * target / vol
    return Draft(
        {"capital": capital, "target": target, "vol": vol},
        "capital × target / asset volatility",
        number_key(round(size), 0, unit="VND"),
        lambda L: [
            t(
                L,
                f"Capital {vnd(capital, L)}, volatility target {pct(target, L, 0)}, asset "
                f"volatility {pct(vol, L, 0)}. What position size hits the target?",
                f"Vốn {vnd(capital, L)}, mục tiêu biến động {pct(target, L, 0)}, độ biến động "
                f"tài sản {pct(vol, L, 0)}. Quy mô vị thế nào đạt mục tiêu?",
            ),
            t(
                L,
                f"Size a single-asset position for {pct(target, L, 0)} portfolio volatility: "
                f"capital {vnd(capital, L)}, asset σ {pct(vol, L, 0)}.",
                f"Xác định quy mô vị thế một tài sản để danh mục biến động {pct(target, L, 0)}: "
                f"vốn {vnd(capital, L)}, σ tài sản {pct(vol, L, 0)}.",
            ),
        ],
        lambda L: [
            t(
                L,
                "Position = capital × target σ / asset σ.",
                "Vị thế = vốn × σ mục tiêu / σ tài sản.",
            ),
            f"{vnd(capital, L)} × {num(target, L, 2)} / {num(vol, L, 2)} = {vnd(round(size), L)}.",
        ],
        lambda L: vnd(round(size), L),
    )


def _cov2(rng):
    s1 = round(rng.uniform(0.12, 0.35), 2)
    s2 = round(rng.uniform(0.12, 0.35), 2)
    rho = round(rng.uniform(-0.3, 0.8), 1)
    cov = [[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]]
    return s1, s2, rho, cov


def _cov_text(L, s1, s2, rho):
    return t(
        L,
        f"asset 1 volatility {pct(s1, L, 0)}, asset 2 volatility {pct(s2, L, 0)}, "
        f"correlation {num(rho, L, 1)}",
        f"độ biến động tài sản 1 là {pct(s1, L, 0)}, tài sản 2 là {pct(s2, L, 0)}, tương quan "
        f"{num(rho, L, 1)}",
    )


@register("portfolio_volatility", "portfolio", 1, "Volatility of a two-asset portfolio")
def _pvol(rng) -> Draft:
    s1, s2, rho, cov = _cov2(rng)
    w1 = round(rng.uniform(0.2, 0.8), 2)
    w = [w1, round(1 - w1, 2)]
    vol = prisk.portfolio_volatility(w, cov)
    var = prisk.portfolio_variance(w, cov)
    return Draft(
        {"w": w, "s1": s1, "s2": s2, "rho": rho},
        "vietquant.portfolio.risk.portfolio_volatility",
        number_key(vol, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Weights {pct(w[0], L, 0)} / {pct(w[1], L, 0)}; {_cov_text(L, s1, s2, rho)}. "
                "What is the portfolio volatility?",
                f"Tỷ trọng {pct(w[0], L, 0)} / {pct(w[1], L, 0)}; {_cov_text(L, s1, s2, rho)}. "
                "Độ biến động danh mục là bao nhiêu?",
            ),
            t(
                L,
                f"Two assets: {_cov_text(L, s1, s2, rho)}. Portfolio weights "
                f"{pct(w[0], L, 0)} and {pct(w[1], L, 0)}. Compute σp.",
                f"Hai tài sản: {_cov_text(L, s1, s2, rho)}. Tỷ trọng {pct(w[0], L, 0)} và "
                f"{pct(w[1], L, 0)}. Tính σp.",
            ),
        ],
        lambda L: [
            "σp² = w1²σ1² + w2²σ2² + 2w1w2ρσ1σ2.",
            f"σp² = {num(var, L, 6)}.",
            f"σp = {pct(vol, L, 4)}.",
        ],
        lambda L: pct(vol, L),
    )


@register("risk_contribution", "portfolio", 2, "Share of risk from asset 1")
def _rc(rng) -> Draft:
    s1, s2, rho, cov = _cov2(rng)
    w1 = round(rng.uniform(0.2, 0.8), 2)
    w = [w1, round(1 - w1, 2)]
    rc = prisk.risk_contributions(w, cov)[0]
    mr = prisk.marginal_risk(w, cov)[0]
    vol = prisk.portfolio_volatility(w, cov)
    return Draft(
        {"w": w, "s1": s1, "s2": s2, "rho": rho},
        "vietquant.portfolio.risk.risk_contributions",
        number_key(rc, 1, percent=True),
        lambda L: [
            t(
                L,
                f"Weights {pct(w[0], L, 0)} / {pct(w[1], L, 0)}; {_cov_text(L, s1, s2, rho)}. "
                "What share of portfolio risk comes from asset 1 (Euler decomposition)?",
                f"Tỷ trọng {pct(w[0], L, 0)} / {pct(w[1], L, 0)}; {_cov_text(L, s1, s2, rho)}. "
                "Tài sản 1 đóng góp bao nhiêu phần rủi ro danh mục (phân rã Euler)?",
            ),
            t(
                L,
                f"Euler risk contribution of asset 1, as a fraction of σp: "
                f"{_cov_text(L, s1, s2, rho)}, weights {pct(w[0], L, 0)} / {pct(w[1], L, 0)}.",
                f"Đóng góp rủi ro Euler của tài sản 1, tính theo tỷ lệ σp: "
                f"{_cov_text(L, s1, s2, rho)}, tỷ trọng {pct(w[0], L, 0)} / {pct(w[1], L, 0)}.",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Marginal risk ∂σp/∂w1 = (Σw)1 / σp = {num(mr, L, 6)}; σp = {pct(vol, L, 4)}.",
                f"Rủi ro biên ∂σp/∂w1 = (Σw)1 / σp = {num(mr, L, 6)}; σp = {pct(vol, L, 4)}.",
            ),
            t(
                L,
                f"Share = w1 × marginal / σp = {pct(rc, L, 3)}.",
                f"Tỷ lệ = w1 × rủi ro biên / σp = {pct(rc, L, 3)}.",
            ),
        ],
        lambda L: pct(rc, L, 1),
    )


@register("min_variance_weight", "portfolio", 2, "Two-asset minimum-variance weight")
def _minvar(rng) -> Draft:
    s1, s2, rho, cov = _cov2(rng)
    w = minimum_variance(cov).weights[0]
    c = cov[0][1]
    return Draft(
        {"s1": s1, "s2": s2, "rho": rho},
        "vietquant.portfolio.optimize.minimum_variance",
        number_key(w, 1, percent=True),
        lambda L: [
            t(
                L,
                f"Long-only, fully invested: {_cov_text(L, s1, s2, rho)}. What weight in "
                "asset 1 minimises portfolio variance?",
                f"Chỉ mua, đầu tư toàn bộ vốn: {_cov_text(L, s1, s2, rho)}. Tỷ trọng tài sản 1 "
                "nào làm phương sai danh mục nhỏ nhất?",
            ),
            t(
                L,
                f"Find the minimum-variance weight of asset 1 (weights in [0, 1], sum 1): "
                f"{_cov_text(L, s1, s2, rho)}.",
                f"Tìm tỷ trọng phương sai nhỏ nhất của tài sản 1 (tỷ trọng trong [0, 1], tổng "
                f"bằng 1): {_cov_text(L, s1, s2, rho)}.",
            ),
        ],
        lambda L: [
            "w1 = (σ2² − σ12) / (σ1² + σ2² − 2σ12), "
            + t(L, "clipped to [0, 1].", "giới hạn trong [0, 1]."),
            f"σ1² = {num(cov[0][0], L, 4)}, σ2² = {num(cov[1][1], L, 4)}, σ12 = {num(c, L, 4)}.",
            f"w1 = {pct(w, L, 3)}.",
        ],
        lambda L: pct(w, L, 1),
    )


@register("risk_parity_weight", "portfolio", 2, "Risk-parity weights with uncorrelated assets")
def _rp(rng) -> Draft:
    vols = [round(rng.uniform(0.08, 0.4), 2) for _ in range(3)]
    cov = [[vols[i] ** 2 if i == j else 0.0 for j in range(3)] for i in range(3)]
    w = risk_parity(cov).weights
    inv = [1 / v for v in vols]
    return Draft(
        {"vols": vols},
        "vietquant.portfolio.optimize.risk_parity",
        number_key(w[0], 1, percent=True),
        lambda L: [
            t(
                L,
                f"Three uncorrelated assets with volatilities {pct_list(vols, L, 0)}. In an "
                "equal-risk-contribution portfolio, what is the weight of the first asset?",
                f"Ba tài sản không tương quan với độ biến động {pct_list(vols, L, 0)}. Trong danh "
                "mục đóng góp rủi ro bằng nhau, tỷ trọng tài sản đầu tiên là bao nhiêu?",
            ),
            t(
                L,
                f"Risk parity, zero correlations, vols {pct_list(vols, L, 0)}: weight of asset 1?",
                f"Risk parity, tương quan bằng 0, độ biến động {pct_list(vols, L, 0)}: tỷ trọng "
                "tài sản 1?",
            ),
        ],
        lambda L: [
            t(
                L,
                "With zero correlation, equal risk means w_i ∝ 1/σ_i.",
                "Khi tương quan bằng 0, rủi ro bằng nhau nghĩa là w_i ∝ 1/σ_i.",
            ),
            "1/σ: " + "; ".join(num(x, L, 4) for x in inv) + ".",
            f"w1 = {num(inv[0], L, 4)} / {num(sum(inv), L, 4)} = {pct(w[0], L, 3)}.",
        ],
        lambda L: pct(w[0], L, 1),
    )
