"""Exercise bank: maths foundations, time series and stochastic calculus (private; see ``tasks``).

Stages 0 to 2 of the course.  Every key is computed by a VietQuant function from the numbers the
question shows (matrices and prices are rounded to the displayed precision first).
"""

from __future__ import annotations

import math

from vietquant.numerics import cholesky, eigh
from vietquant.numerics.special import normal_cdf
from vietquant.stats import acf, arma_acf
from vietquant.stats.volatility import GarchModel
from vietquant.synth.calibrate import fit_gbm
from vietquant.training._bankkit import num, number_key, pct, t, whole
from vietquant.training.tasks import Draft, register


def _list(values, lang: str, decimals: int = 2) -> str:
    sep = "; " if lang == "vi" else ", "
    return sep.join(num(v, lang, decimals) for v in values)


# ------------------------------------------------------------------------------ stage 0


@register("mc_standard_error", "foundations", 1, "Paths needed for a Monte Carlo standard error")
def _mc_se(rng) -> Draft:
    s = round(rng.uniform(4.0, 40.0), 1)
    eps = rng.choice([0.05, 0.1, 0.2, 0.25])
    n = math.ceil((s / eps) ** 2 - 1e-9)
    return Draft(
        {"std": s, "target_se": eps},
        "sample-mean standard error: se = std / sqrt(n)",
        number_key(n, 0, unit="paths"),
        lambda L: [
            t(
                L,
                f"A Monte Carlo price averages n independent payoffs whose standard deviation "
                f"is {num(s, L, 1)} per path. How many paths bring the standard error of the "
                f"price to at most {num(eps, L, 2)}? Round up to a whole number.",
                f"Một giá Monte Carlo lấy trung bình n khoản chi trả độc lập, độ lệch chuẩn "
                f"{num(s, L, 1)} mỗi đường. Cần bao nhiêu đường để sai số chuẩn của giá không "
                f"quá {num(eps, L, 2)}? Làm tròn lên thành số nguyên.",
            ),
            t(
                L,
                f"Payoff standard deviation {num(s, L, 1)}; target standard error "
                f"{num(eps, L, 2)}. Smallest number of independent paths?",
                f"Độ lệch chuẩn khoản chi trả {num(s, L, 1)}; sai số chuẩn mục tiêu "
                f"{num(eps, L, 2)}. Số đường độc lập nhỏ nhất là bao nhiêu?",
            ),
        ],
        lambda L: [
            t(
                L,
                "The standard error of a mean of n independent draws is std / √n.",
                "Sai số chuẩn của trung bình n lần rút độc lập là std / √n.",
            ),
            f"n ≥ (std / se)² = ({num(s, L, 1)} / {num(eps, L, 2)})² = "
            f"{num((s / eps) ** 2, L, 2)}.",
            t(L, f"Rounded up: {whole(n, L)} paths.", f"Làm tròn lên: {whole(n, L)} đường."),
        ],
        lambda L: t(L, f"{whole(n, L)} paths", f"{whole(n, L)} đường"),
    )


def _cov_matrix(rng) -> tuple[list[list[float]], float, float, float]:
    s1, s2 = round(rng.uniform(0.10, 0.30), 2), round(rng.uniform(0.15, 0.40), 2)
    rho = round(rng.uniform(0.15, 0.85), 2)
    a, c, b = round(s1 * s1, 4), round(rho * s1 * s2, 4), round(s2 * s2, 4)
    return [[a, c], [c, b]], s1, s2, rho


@register("cholesky_entry", "foundations", 2, "Cholesky factor of a two-asset covariance matrix")
def _chol(rng) -> Draft:
    cov, s1, s2, rho = _cov_matrix(rng)
    low = cholesky(cov)
    a, c, b = cov[0][0], cov[0][1], cov[1][1]
    return Draft(
        {"cov": cov},
        "vietquant.numerics.linalg.cholesky",
        number_key(low[1][1], 4),
        lambda L: [
            t(
                L,
                f"Two assets have the covariance matrix [[{num(a, L, 4)}, {num(c, L, 4)}], "
                f"[{num(c, L, 4)}, {num(b, L, 4)}]]. Its Cholesky factor L (lower triangular, "
                "L·Lᵀ = Σ) is used to turn independent normal draws into correlated returns. "
                "What is the entry L22?",
                f"Hai tài sản có ma trận hiệp phương sai [[{num(a, L, 4)}, {num(c, L, 4)}], "
                f"[{num(c, L, 4)}, {num(b, L, 4)}]]. Thừa số Cholesky L (tam giác dưới, L·Lᵀ = Σ) "
                "dùng để biến các số chuẩn độc lập thành lợi suất tương quan. Giá trị L22 là "
                "bao nhiêu?",
            ),
            t(
                L,
                f"Cholesky of Σ = [[{num(a, L, 4)}, {num(c, L, 4)}], [{num(c, L, 4)}, "
                f"{num(b, L, 4)}]]: find L22 in Σ = L·Lᵀ.",
                f"Phân rã Cholesky của Σ = [[{num(a, L, 4)}, {num(c, L, 4)}], [{num(c, L, 4)}, "
                f"{num(b, L, 4)}]]: tìm L22 trong Σ = L·Lᵀ.",
            ),
        ],
        lambda L: [
            f"L11 = √{num(a, L, 4)} = {num(low[0][0], L, 4)}.",
            f"L21 = {num(c, L, 4)} / L11 = {num(low[1][0], L, 4)}.",
            f"L22 = √({num(b, L, 4)} − L21²) = {num(low[1][1], L, 4)}.",
        ],
        lambda L: num(low[1][1], L, 4),
    )


@register("pca_first_share", "foundations", 2, "Variance share of the first principal component")
def _pca(rng) -> Draft:
    cov, *_ = _cov_matrix(rng)
    values, _ = eigh(cov)
    top = max(values)
    total = cov[0][0] + cov[1][1]
    share = top / total
    return Draft(
        {"cov": cov},
        "vietquant.numerics.linalg.eigh",
        number_key(share, 2, percent=True),
        lambda L: [
            t(
                L,
                f"The covariance matrix of two returns is [[{num(cov[0][0], L, 4)}, "
                f"{num(cov[0][1], L, 4)}], [{num(cov[0][1], L, 4)}, {num(cov[1][1], L, 4)}]]. "
                "What share of the total variance does the first principal component carry "
                "(largest eigenvalue over the trace)?",
                f"Ma trận hiệp phương sai của hai lợi suất là [[{num(cov[0][0], L, 4)}, "
                f"{num(cov[0][1], L, 4)}], [{num(cov[0][1], L, 4)}, {num(cov[1][1], L, 4)}]]. "
                "Thành phần chính thứ nhất chiếm bao nhiêu phần tổng phương sai (trị riêng lớn "
                "nhất chia cho vết)?",
            ),
            t(
                L,
                f"PCA of Σ = [[{num(cov[0][0], L, 4)}, {num(cov[0][1], L, 4)}], "
                f"[{num(cov[0][1], L, 4)}, {num(cov[1][1], L, 4)}]]: variance explained by the "
                "first component?",
                f"PCA của Σ = [[{num(cov[0][0], L, 4)}, {num(cov[0][1], L, 4)}], "
                f"[{num(cov[0][1], L, 4)}, {num(cov[1][1], L, 4)}]]: phần phương sai được thành "
                "phần thứ nhất giải thích?",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Eigenvalues: {_list(sorted(values), L, 5)}; trace = {num(total, L, 4)}.",
                f"Trị riêng: {_list(sorted(values), L, 5)}; vết = {num(total, L, 4)}.",
            ),
            f"{num(top, L, 5)} / {num(total, L, 4)} = {pct(share, L, 2)}.",
        ],
        lambda L: pct(share, L, 2),
    )


# ------------------------------------------------------------------------------ stage 1


@register("sample_acf_lag", "time_series", 2, "Lag-1 sample autocorrelation of a short series")
def _acf(rng) -> Draft:
    phi = rng.choice([-0.5, -0.3, 0.4, 0.6])
    x, prev = [], 0.0
    for _ in range(10):
        prev = phi * prev + rng.gauss(0.0, 1.0)
        x.append(round(prev, 2))
    r1 = acf(x, 1)[1]
    mean = sum(x) / len(x)
    num_ = sum((x[i] - mean) * (x[i - 1] - mean) for i in range(1, len(x)))
    den = sum((v - mean) ** 2 for v in x)
    return Draft(
        {"x": x},
        "vietquant.stats.acf.acf",
        number_key(r1, 3),
        lambda L: [
            t(
                L,
                f"Ten consecutive daily returns (in %): {_list(x, L)}. Compute the lag-1 sample "
                "autocorrelation, with the mean removed and the sum of squared deviations over "
                "all ten points as the denominator.",
                f"Mười lợi suất ngày liên tiếp (đơn vị %): {_list(x, L)}. Tính tự tương quan mẫu "
                "bậc 1, trừ trung bình và lấy tổng bình phương độ lệch của cả mười điểm làm mẫu "
                "số.",
            ),
            t(
                L,
                f"Series: {_list(x, L)}. What is the lag-1 autocorrelation (biased estimator: "
                "the same denominator Σ(x − mean)² at every lag)?",
                f"Chuỗi: {_list(x, L)}. Tự tương quan bậc 1 là bao nhiêu (ước lượng chệch: cùng "
                "mẫu số Σ(x − trung bình)² cho mọi bậc)?",
            ),
        ],
        lambda L: [
            t(L, f"Mean = {num(mean, L, 4)}.", f"Trung bình = {num(mean, L, 4)}."),
            t(
                L,
                f"Σ (x_t − mean)(x_(t−1) − mean) = {num(num_, L, 4)}; "
                f"Σ (x_t − mean)² = {num(den, L, 4)}.",
                f"Σ (x_t − trung bình)(x_(t−1) − trung bình) = {num(num_, L, 4)}; "
                f"Σ (x_t − trung bình)² = {num(den, L, 4)}.",
            ),
            f"ρ₁ = {num(num_, L, 4)} / {num(den, L, 4)} = {num(r1, L, 4)}.",
        ],
        lambda L: num(r1, L, 3),
    )


@register("arma11_acf", "time_series", 3, "Theoretical autocorrelation of an ARMA(1,1)")
def _arma(rng) -> Draft:
    phi = rng.choice([0.3, 0.5, 0.6, 0.8])
    theta = rng.choice([-0.4, -0.2, 0.3, 0.5])
    lag = rng.choice([1, 2])
    rho = arma_acf([phi], [theta], lag)
    rho1 = (1 + phi * theta) * (phi + theta) / (1 + 2 * phi * theta + theta * theta)
    return Draft(
        {"phi": phi, "theta": theta, "lag": lag},
        "vietquant.stats.arima.arma_acf",
        number_key(rho[lag], 4),
        lambda L: [
            t(
                L,
                f"An ARMA(1,1) process x_t = φ·x_(t−1) + ε_t + θ·ε_(t−1) has φ = "
                f"{num(phi, L, 1)} and θ = {num(theta, L, 1)}. What is its theoretical "
                f"autocorrelation at lag {lag}?",
                f"Quá trình ARMA(1,1) x_t = φ·x_(t−1) + ε_t + θ·ε_(t−1) có φ = "
                f"{num(phi, L, 1)} và θ = {num(theta, L, 1)}. Tự tương quan lý thuyết ở bậc "
                f"{lag} là bao nhiêu?",
            ),
            t(
                L,
                f"ARMA(1,1) with φ = {num(phi, L, 1)}, θ = {num(theta, L, 1)}: ρ at lag {lag}.",
                f"ARMA(1,1) với φ = {num(phi, L, 1)}, θ = {num(theta, L, 1)}: ρ ở bậc {lag}.",
            ),
        ],
        lambda L: [
            "ρ₁ = (1 + φθ)(φ + θ) / (1 + 2φθ + θ²) "
            f"= {num(rho1, L, 4)}; "
            + t(L, "for k ≥ 2, ρ_k = φ·ρ_(k−1).", "với k ≥ 2, ρ_k = φ·ρ_(k−1)."),
            f"ρ_{lag} = {num(rho[lag], L, 4)}.",
        ],
        lambda L: num(rho[lag], L, 4),
    )


def _garch_inputs(rng) -> tuple[float, float, float, float]:
    alpha = rng.choice([0.05, 0.08, 0.10])
    beta = rng.choice([0.85, 0.88, 0.90]) if alpha < 0.10 else rng.choice([0.85, 0.88])
    long_var = rng.choice([1.0, 1.5, 2.0, 2.5])  # (% per day)²
    omega = round((1.0 - alpha - beta) * long_var, 4)
    return omega, alpha, beta, long_var


@register("garch_next_vol", "time_series", 3, "Next-day GARCH(1,1) volatility after three returns")
def _garch_next(rng) -> Draft:
    omega, alpha, beta, _ = _garch_inputs(rng)
    last = [round(rng.gauss(0.0, 1.3), 2) for _ in range(3)]
    model = GarchModel(mu=0.0, omega=omega, alpha=alpha, beta=beta, loglik=0.0, n_obs=0)
    sigma = model.forecast(1, last_returns=last)[0]
    path = model.sigma_path(last)
    return Draft(
        {"omega": omega, "alpha": alpha, "beta": beta, "returns": last},
        "vietquant.stats.volatility.GarchModel.forecast",
        number_key(sigma, 4),
        lambda L: [
            t(
                L,
                f"A GARCH(1,1) for daily returns in % has mean 0, ω = {num(omega, L, 4)}, "
                f"α = {num(alpha, L, 2)}, β = {num(beta, L, 2)}. Start the variance recursion "
                "σ²_t = ω + α·r²_(t−1) + β·σ²_(t−1) at the long-run variance, feed it the "
                f"returns {_list(last, L)} (in %) in this order, and give the volatility forecast "
                "for the next day, in % per day.",
                f"Mô hình GARCH(1,1) cho lợi suất ngày (đơn vị %) có trung bình 0, ω = "
                f"{num(omega, L, 4)}, α = {num(alpha, L, 2)}, β = {num(beta, L, 2)}. Bắt đầu đệ "
                "quy phương sai σ²_t = ω + α·r²_(t−1) + β·σ²_(t−1) từ phương sai dài hạn, đưa "
                f"vào lần lượt các lợi suất {_list(last, L)} (%), rồi cho dự báo độ biến động "
                "ngày kế tiếp, theo % mỗi ngày.",
            ),
            t(
                L,
                f"GARCH(1,1): ω = {num(omega, L, 4)}, α = {num(alpha, L, 2)}, β = "
                f"{num(beta, L, 2)}, mean 0, initial variance = ω / (1 − α − β). Returns (%): "
                f"{_list(last, L)}. Volatility forecast for the next day?",
                f"GARCH(1,1): ω = {num(omega, L, 4)}, α = {num(alpha, L, 2)}, β = "
                f"{num(beta, L, 2)}, trung bình 0, phương sai ban đầu = ω / (1 − α − β). Lợi "
                f"suất (%): {_list(last, L)}. Dự báo độ biến động ngày kế tiếp?",
            ),
        ],
        lambda L: [
            f"σ²₀ = ω / (1 − α − β) = {num(path[0] ** 2, L, 4)}.",
            *(
                f"σ²_{i + 1} = {num(omega, L, 4)} + {num(alpha, L, 2)}·({num(last[i], L, 2)})² + "
                f"{num(beta, L, 2)}·{num(path[i] ** 2, L, 4)} = {num(path[i + 1] ** 2, L, 4)}."
                for i in range(3)
            ),
            f"σ = √{num(path[3] ** 2, L, 4)} = {num(sigma, L, 4)} %.",
        ],
        lambda L: num(sigma, L, 4),
    )


@register("garch_half_life", "time_series", 2, "Half-life of a GARCH(1,1) volatility shock")
def _garch_half(rng) -> Draft:
    alpha = rng.choice([0.04, 0.06, 0.08, 0.10])
    beta = rng.choice([0.82, 0.86, 0.88, 0.89])
    model = GarchModel(mu=0.0, omega=0.01, alpha=alpha, beta=beta, loglik=0.0, n_obs=0)
    half = model.half_life
    return Draft(
        {"alpha": alpha, "beta": beta},
        "vietquant.stats.volatility.GarchModel.half_life",
        number_key(half, 1, unit="days"),
        lambda L: [
            t(
                L,
                f"A daily GARCH(1,1) has α = {num(alpha, L, 2)} and β = {num(beta, L, 2)}. "
                "After how many days does a variance shock decay to half of its initial gap "
                "from the long-run variance? (The gap shrinks by α + β each day.)",
                f"GARCH(1,1) theo ngày có α = {num(alpha, L, 2)} và β = {num(beta, L, 2)}. Sau "
                "bao nhiêu ngày một cú sốc phương sai giảm còn một nửa độ lệch ban đầu so với "
                "phương sai dài hạn? (Độ lệch co lại α + β mỗi ngày.)",
            ),
            t(
                L,
                f"Half-life in days of a GARCH(1,1) with α = {num(alpha, L, 2)}, β = "
                f"{num(beta, L, 2)}.",
                f"Chu kỳ bán rã (ngày) của GARCH(1,1) với α = {num(alpha, L, 2)}, β = "
                f"{num(beta, L, 2)}.",
            ),
        ],
        lambda L: [
            f"α + β = {num(alpha + beta, L, 2)}.",
            f"(α + β)^h = {num(0.5, L, 1)} → h = ln {num(0.5, L, 1)} / ln "
            f"{num(alpha + beta, L, 2)} = {num(half, L, 3)}.",
        ],
        lambda L: t(L, f"{num(half, L, 1)} days", f"{num(half, L, 1)} ngày"),
    )


# ------------------------------------------------------------------------------ stage 2


@register("gbm_fit_drift", "stochastic", 3, "Annualised GBM drift from daily closes")
def _gbm_fit(rng) -> Draft:
    p, prices = round(rng.uniform(40.0, 120.0), 2), []
    for _ in range(8):
        prices.append(p)
        p = round(p * math.exp(rng.gauss(0.0004, 0.012)), 2)
    fit = fit_gbm(prices, 1.0 / 252.0)
    logs = [math.log(b / a) for a, b in zip(prices, prices[1:], strict=False)]
    mean = sum(logs) / len(logs)
    var = sum((r - mean) ** 2 for r in logs) / len(logs)
    return Draft(
        {"prices": prices},
        "vietquant.synth.calibrate.fit_gbm",
        number_key(fit.mu, 2),
        lambda L: [
            t(
                L,
                f"Eight daily closes: {_list(prices, L)}. Fit a geometric Brownian motion with "
                "Δt = 1/252: σ̂² = Var(log returns) / Δt with the divisor n (maximum "
                "likelihood), μ̂ = mean(log returns) / Δt + σ̂² / 2. What is μ̂ per year, as a "
                "fraction?",
                f"Tám giá đóng cửa ngày: {_list(prices, L)}. Khớp chuyển động Brown hình học "
                "với Δt = 1/252: σ̂² = Var(lợi suất log) / Δt chia cho n (cực đại hợp lý), "
                "μ̂ = trung bình(lợi suất log) / Δt + σ̂² / 2. μ̂ mỗi năm là bao nhiêu, dưới "
                "dạng số thập phân?",
            ),
            t(
                L,
                f"GBM calibration on closes {_list(prices, L)} (Δt = 1/252, divisor n for the "
                "variance): the annual drift μ̂ including the Itô term?",
                f"Hiệu chỉnh GBM trên giá đóng cửa {_list(prices, L)} (Δt = 1/252, chia n cho "
                "phương sai): độ trôi năm μ̂ gồm cả số hạng Itô?",
            ),
        ],
        lambda L: [
            f"m = {num(mean, L, 6)}, Var = {num(var, L, 8)}.",
            f"σ̂² = {num(var, L, 8)} × 252 = {num(fit.sigma**2, L, 5)}.",
            f"μ̂ = {num(mean, L, 6)} × 252 + {num(fit.sigma**2, L, 5)} / 2 = {num(fit.mu, L, 4)}.",
        ],
        lambda L: num(fit.mu, L, 2),
    )


def _gbm_inputs(rng) -> tuple[float, float, float, float, float]:
    s0 = round(rng.uniform(40.0, 120.0), 1)
    mu = rng.choice([0.04, 0.08, 0.12, 0.15])
    sigma = rng.choice([0.20, 0.25, 0.30, 0.40])
    horizon = rng.choice([0.25, 0.5, 1.0])
    k = round(s0 * rng.choice([0.9, 1.0, 1.05, 1.1]), 1)
    return s0, mu, sigma, horizon, k


@register("gbm_prob_above", "stochastic", 2, "Probability that a GBM ends above a level")
def _gbm_prob(rng) -> Draft:
    s0, mu, sigma, horizon, k = _gbm_inputs(rng)
    m = (math.log(s0 / k) + (mu - 0.5 * sigma * sigma) * horizon) / (sigma * math.sqrt(horizon))
    prob = normal_cdf(m)
    return Draft(
        {"s0": s0, "mu": mu, "sigma": sigma, "horizon": horizon, "level": k},
        "vietquant.numerics.special.normal_cdf",
        number_key(prob, 2, percent=True),
        lambda L: [
            t(
                L,
                f"A price follows dS = μS dt + σS dW with S₀ = {num(s0, L, 1)}, μ = "
                f"{pct(mu, L, 0)} and σ = {pct(sigma, L, 0)} per year. What is the real-world "
                f"probability that S is above {num(k, L, 1)} after {num(horizon, L, 2)} years?",
                f"Giá theo dS = μS dt + σS dW với S₀ = {num(s0, L, 1)}, μ = {pct(mu, L, 0)} và "
                f"σ = {pct(sigma, L, 0)} mỗi năm. Xác suất thực tế giá cao hơn {num(k, L, 1)} "
                f"sau {num(horizon, L, 2)} năm là bao nhiêu?",
            ),
            t(
                L,
                f"GBM with S₀ = {num(s0, L, 1)}, μ = {pct(mu, L, 0)}, σ = {pct(sigma, L, 0)}: "
                f"P(S_T > {num(k, L, 1)}) for T = {num(horizon, L, 2)} years?",
                f"GBM với S₀ = {num(s0, L, 1)}, μ = {pct(mu, L, 0)}, σ = {pct(sigma, L, 0)}: "
                f"P(S_T > {num(k, L, 1)}) với T = {num(horizon, L, 2)} năm?",
            ),
        ],
        lambda L: [
            t(
                L,
                "ln S_T is normal with mean ln S₀ + (μ − σ²/2)T and standard deviation σ√T "
                "(Itô's lemma).",
                "ln S_T có phân phối chuẩn, trung bình ln S₀ + (μ − σ²/2)T và độ lệch chuẩn "
                "σ√T (bổ đề Itô).",
            ),
            f"z = [ln(S₀/K) + (μ − σ²/2)T] / (σ√T) = {num(m, L, 4)}.",
            f"P = Φ(z) = {pct(prob, L, 2)}.",
        ],
        lambda L: pct(prob, L, 2),
    )


@register("gbm_interval_upper", "stochastic", 2, "Upper end of a 95% GBM interval")
def _gbm_interval(rng) -> Draft:
    s0, mu, sigma, horizon, _ = _gbm_inputs(rng)
    z = 1.96  # the z value both phrasings of the question state
    centre = math.log(s0) + (mu - 0.5 * sigma * sigma) * horizon
    spread = sigma * math.sqrt(horizon)
    upper = math.exp(centre + z * spread)
    return Draft(
        {"s0": s0, "mu": mu, "sigma": sigma, "horizon": horizon},
        "S₀·exp((μ − σ²/2)T + z·σ√T) with the z = 1.96 the question states",
        number_key(upper, 2),
        lambda L: [
            t(
                L,
                f"A price follows dS = μS dt + σS dW with S₀ = {num(s0, L, 1)}, μ = "
                f"{pct(mu, L, 0)} and σ = {pct(sigma, L, 0)} per year. What is the upper end "
                f"of the central 95% interval of S after {num(horizon, L, 2)} years? Use "
                "z = 1.96.",
                f"Giá theo dS = μS dt + σS dW với S₀ = {num(s0, L, 1)}, μ = {pct(mu, L, 0)} và "
                f"σ = {pct(sigma, L, 0)} mỗi năm. Đầu trên của khoảng giữa 95% của S sau "
                f"{num(horizon, L, 2)} năm là bao nhiêu? Dùng z = 1,96.",
            ),
            t(
                L,
                f"GBM, S₀ = {num(s0, L, 1)}, μ = {pct(mu, L, 0)}, σ = {pct(sigma, L, 0)}, "
                f"T = {num(horizon, L, 2)}: upper bound of the 95% interval (z = 1.96).",
                f"GBM, S₀ = {num(s0, L, 1)}, μ = {pct(mu, L, 0)}, σ = {pct(sigma, L, 0)}, "
                f"T = {num(horizon, L, 2)}: cận trên khoảng 95% (z = 1,96).",
            ),
        ],
        lambda L: [
            f"ln S₀ + (μ − σ²/2)T = {num(centre, L, 5)}; σ√T = {num(spread, L, 5)}.",
            f"ln S_up = {num(centre, L, 5)} + 1{t(L, '.', ',')}96 × {num(spread, L, 5)} = "
            f"{num(math.log(upper), L, 5)}.",
            f"S_up = exp(ln S_up) = {num(upper, L, 2)}.",
        ],
        lambda L: num(upper, L, 2),
    )
