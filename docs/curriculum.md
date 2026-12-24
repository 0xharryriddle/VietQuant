---
description: "A staged study path from mathematics to production high-frequency trading: books and courses to read, the formulas to master, the VietQuant modules, docs, tutorials and lessons that practise each stage, and where the vietquant learn course does and does not reach."
---

# Curriculum: from mathematics to production HFT

This page is a reading and practice path in seven stages, written for someone who wants to get from a first course in probability to running and judging a market-making system. Each stage lists what to read, the concepts and formulas that stage needs, where VietQuant lets you practise them, and what the built-in `vietquant learn` course covers and does not.

It is a map, not a promise of outcomes. The books are listed with what their publisher or author page says about them; the pages were read, not the chapters, so "covers X" means "the page says it covers X". Formulas are standard definitions with every symbol defined.

The companion pages are the [atlas](atlas.md) (strategies and their mathematics, with evidence), the [HFT playbook](hft-playbook.md) (one practitioner's principles, quoted) and [Learn](learn.md) (the course itself).

## How to use this page

1. **Start with the compass below**, then pick the stage where you are weakest. The stages build on each other in order, but you do not have to finish one before touching the next.
2. **Practise in the library.** Each stage names modules you can import and tutorials you can run. Every snippet on this page was run with `uv run --no-sync python` against this repository.
3. **Check yourself with `vietquant learn`.** It has exercises with numbers seeded by a student id, graded by the library. The [coverage table](#where-vietquant-learn-reaches) says which stages it reaches.

```bash
vietquant learn list --lang en                  # the lessons with your progress
vietquant learn lesson market_making --lang en  # read one, as Markdown
vietquant learn exercise market_making --student ann --lang en
```

## The practitioner compass

Before the stages, one piece of advice from the HFT side. In his thread for people starting out ([21 March 2023](https://threadreaderapp.com/thread/1637986806749872128.html)), Jeff Yan says: "Cast a wide net when exploring, but quickly focus in when you have a lead. The zero to one moment of live pnl should be your first goal." In his [mega-thread index](https://threadreaderapp.com/thread/1650868903114067968.html): "your edge is a service you are providing to make markets more efficient. Therefore it's important to deeply understand market microstructure." And on the language to start in ([9 April](https://threadreaderapp.com/thread/1645071419724926976.html)): "If I had started with rust or C++ from day 1, there would've been no trading. Start where you're comfortable." These are one practitioner's opinions; the [playbook](hft-playbook.md) puts them next to the tools.

## Stage 0: Mathematics

Probability, linear algebra, optimisation and numerics: the vocabulary of everything after.

**Read.**

| Item | What its page says |
|---|---|
| [Blitzstein and Hwang, *Introduction to Probability*, 2nd ed.](https://www.routledge.com/Introduction-to-Probability-Second-Edition/Blitzstein-Hwang/p/book/9781138369917) | "Developed from celebrated Harvard statistics lectures", ranging "from coincidences and paradoxes to Google PageRank and Markov chain Monte Carlo (MCMC)", with simulations in R at the end of each chapter |
| [Strang, MIT OCW 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) | "a basic subject on matrix theory and linear algebra": systems of equations, vector spaces, determinants, eigenvalues, similarity, positive definite matrices |
| [Boyd and Vandenberghe, *Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/) and [Stanford EE364A](https://web.stanford.edu/class/ee364a/) | The book is hosted by the authors, with lecture slides; the course is taught by Stephen Boyd; example code in CVX, CVXOPT and CVXPY |
| [Glasserman, *Monte Carlo Methods in Financial Engineering*](https://link.springer.com/book/10.1007/978-0-387-21617-1) | Monte Carlo for derivatives pricing, "techniques for improving simulation accuracy and efficiency", price sensitivities, American options, market and credit risk. The bridge to Stage 2 |

**Key concepts and formulas.**

- Law of large numbers and the central limit theorem: `√n(X̄_n - μ) ⇒ N(0,σ^2)` for `n` independent observations with mean `μ` and variance `σ^2`. The standard error `σ/√n` is why Monte Carlo needs variance reduction.
- Conditional expectation, with the tower property `E[X] = E[E[X|G]]` for a sub-σ-algebra `G` (an information set).
- Covariance matrix `Σ = QΛ Qᵀ` (`Q` orthonormal eigenvectors, `Λ` eigenvalues), correlated normals `X = μ + Lz` with `Σ = LLᵀ` (Cholesky) and `z ~ N(0,I)`; principal components keep the top `k` eigenpairs.
- Least squares `β̂ = (Xᵀ X)⁻¹ Xᵀ y` for regressor matrix `X` and response `y`.
- Mean–variance as a convex quadratic program: `min_w (1/2)wᵀ Σ w - γ⁻¹ μᵀ w` subject to `1ᵀ w = 1`, `w ≥ 0`, with expected returns `μ` and risk aversion `γ`.
- Newton's method `x_{k+1} = x_k - H(x_k)⁻¹∇f(x_k)` with Hessian `H`.

**Practise in VietQuant.**

- `vietquant.numerics` (Cholesky, LU, QR, Jacobi eigen, root finding, quadrature, Sobol sequences, reverse-mode differentiation, PDE solvers): [Numerics](numerics.md). It is pure Python, "sized for calibration, not bulk data" ([Quant math](quant-math.md)), and does not have an SVD.
- `vietquant.stats.distributions` and `stats.bootstrap`; `vietquant.synth` for simulation; [Tutorial 29](tutorials/29-quant-mathematics.md) runs the numerics on a VN30F day.
- The quadratic and linear programs inside the optimisers are `portfolio._qp` and `portfolio.lp`. There is no general convex-optimisation front end: the optimisers are fixed problem families ([Portfolio](portfolio.md)).

```python
import math, random
from vietquant.derivatives.pricing import bs_price, implied_vol
from vietquant.numerics.linalg import cholesky
from vietquant.stats.volatility import fit_garch

rng = random.Random(7)

# Stage 0: the error of an average falls as 1/sqrt(n). Monte Carlo price of a call vs Black-Scholes.
s0, k, t, r, sigma = 100.0, 105.0, 0.5, 0.02, 0.25
for n in (1_000, 16_000):
    pay = []
    for _ in range(n):
        z = rng.gauss(0, 1)
        st = s0 * math.exp((r - 0.5 * sigma**2) * t + sigma * math.sqrt(t) * z)
        pay.append(math.exp(-r * t) * max(st - k, 0.0))
    m = sum(pay) / n
    se = (sum((p - m) ** 2 for p in pay) / (n - 1) / n) ** 0.5
    print(f"n={n:6d}  MC price {m:.3f} +- {se:.3f}")
exact = bs_price(s0, k, t, r, sigma)
print(f"Black-Scholes {exact:.3f}; implied vol of that price {implied_vol(exact, s0, k, t, r):.4f}")

# Stage 0: correlated normals from a covariance matrix with Cholesky, Sigma = L L^T
cov = [[0.04, 0.012, 0.0], [0.012, 0.09, 0.02], [0.0, 0.02, 0.01]]
L = cholesky(cov)
print("L[2] =", [round(x, 4) for x in L[2]])

# Stage 1: simulate GARCH(1,1) with known parameters, then recover them and the half-life
omega, alpha, beta = 2e-6, 0.08, 0.90
v, rets = omega / (1 - alpha - beta), []
for _ in range(3000):
    e = math.sqrt(v) * rng.gauss(0, 1)
    rets.append(e)
    v = omega + alpha * e * e + beta * v
g = fit_garch(rets)
print(f"alpha {g.alpha:.3f} beta {g.beta:.3f} persistence {g.persistence:.3f} half-life {g.half_life:.1f} days"
      f"  (true persistence {alpha + beta:.2f}, half-life {math.log(0.5) / math.log(alpha + beta):.1f})")
```

```text
n=  1000  MC price 5.343 +- 0.314
n= 16000  MC price 5.384 +- 0.080
Black-Scholes 5.377; implied vol of that price 0.2500
L[2] = [0.0, 0.068, 0.0733]
alpha 0.087 beta 0.898 persistence 0.985 half-life 45.9 days  (true persistence 0.98, half-life 34.3)
```

Sixteen times the paths cut the standard error from 0.314 to 0.080, a factor of about four. The snippet also reaches into Stage 1: the GARCH fit recovers a persistence of 0.985 against a true 0.98, but the half-life is 45.9 days against 34.3 true, because the half-life depends sharply on the persistence and 3,000 observations pin it down loosely.

**`vietquant learn`.** Lesson 11 (`math_foundations`): the error of an average and Monte Carlo sizing, covariance matrices and Cholesky, principal components, least squares, Newton's method and Kelly. It does not teach probability theory (conditional expectation, convergence modes) or convex optimisation.

**Checkpoint.** You can say why a Monte Carlo estimate with ten times the paths is only about three times as accurate, build correlated normals from a covariance matrix, and state when a quadratic program is convex.

## Stage 1: Statistics and time series

Estimation, tests, stationarity and the volatility and mean-reversion models used for returns.

**Read.**

| Item | What its page says |
|---|---|
| [Casella and Berger, *Statistical Inference*, 2e](https://www.cengage.com/c/statistical-inference-2e-casella-berger/9780534243128/) | Builds theoretical statistics "from the first principles of probability theory", for first-year graduate students |
| [Wasserman, *All of Statistics*](https://link.springer.com/book/10.1007/978-0-387-21736-9) | "for people who want to learn probability and statistics quickly", with non-parametric estimation, bootstrapping and classification |
| [MIT 18.650 Statistics for Applications](https://ocw.mit.edu/courses/18-650-statistics-for-applications-fall-2016/) | "the theoretical foundations for statistical methods that are useful in many applications"; lecture notes, videos and problem sets |
| [Hamilton, *Time Series Analysis*](https://press.princeton.edu/books/hardcover/9780691042893/time-series-analysis) | Vector autoregressions, generalized method of moments, unit roots, time-varying variances, nonlinear time series |
| [Tsay, *Analysis of Financial Time Series*, 3e](https://www.wiley.com/en-us/Analysis+of+Financial+Time+Series%2C+3rd+Edition-p-9780470414354) | Univariate and multiple-asset return series and Bayesian methods; adds "arbitrage, pair trading, realized volatility, and credit risk modeling" |
| [Brockwell and Davis, *Introduction to Time Series and Forecasting*, 3e](https://link.springer.com/book/10.1007/978-3-319-29854-2) | "a working knowledge of time series and forecasting methods", assuming only basic calculus, matrix algebra and elementary statistics |
| [MIT 18.S096 Topics in Mathematics with Applications in Finance](https://ocw.mit.edu/courses/18-s096-topics-in-mathematics-with-applications-in-finance-fall-2013/pages/syllabus/) | Linear algebra, probability, regression, value at risk, time series, volatility modelling, portfolio theory, Itô calculus, Black–Scholes |
| [MIT 15.450 Analytics of Finance](https://ocw.mit.edu/courses/15-450-analytics-of-finance-fall-2010/) | "financial econometrics and statistical inference for financial applications; dynamic optimization; Monte Carlo simulation; stochastic (Itô) calculus" |

**Key concepts and formulas.**

- Maximum likelihood `θ̂ = arg max_θΣ_t log f(x_t;θ)`, with asymptotic variance `I(θ)⁻¹` for Fisher information `I`.
- Sharpe ratio `SR̂ = r̄/s_r` per period (`r̄` the mean excess return, `s_r` the sample standard deviation); scaling by `√m` for `m` periods a year holds only for independent returns.
- Multiple testing: Benjamini–Hochberg rejects every `p_{(i)} ≤ (i/m) q` up to the largest such `i`, for `m` tests and a false-discovery-rate target `q`.
- ARMA`(p,q)`: `φ(B)x_t = θ(B)ε_t` with lag operator `B` and white noise `ε_t`; stationarity needs the roots of `φ` outside the unit circle. Augmented Dickey–Fuller: `Δ y_t = α + γ y_{t-1} + Σ_{i=1}^k δ_i Δ y_{t-i} + ε_t`, testing `H_0:γ = 0`.
- GARCH(1,1): `σ_t^2 = ω + αε_{t-1}^2 + βσ_{t-1}^2` with `ω > 0`, `α,β ≥ 0` and `α + β < 1`; shocks to the variance decay with half-life `ln(1/2)/ln(α + β)`.
- Ornstein–Uhlenbeck: `dX_t = κ(θ - X_t)dt + σ dW_t` with reversion speed `κ` and level `θ`; half-life `ln 2/κ`.
- Kalman filter: `x_t = Fx_{t-1} + w_t`, `y_t = Hx_t + v_t`, gain `K_t = P_{t|t-1} Hᵀ(HP_{t|t-1} Hᵀ + R)⁻¹`.

**Practise in VietQuant.**

- `vietquant.stats`: `acf`, `adf_test`, `arima`, `varmodel` (VAR, Granger, impulse responses), `unitroot` (KPSS, Phillips–Perron, Zivot–Andrews), `volatility` (`fit_garch`), `kalman`, `hmm`, `jump_model`, `breaks`, `bootstrap`, `lasso`, `conformal`, `forecast` (Diebold–Mariano), `cointegration`, `meanreversion`, `evt`, `copulas`, `realized`, `jumps`. Docs: [Time series](time-series.md), [High-frequency econometrics](high-frequency-econometrics.md), [Statistical arbitrage](statistical-arbitrage.md), [Quant math](quant-math.md) (the validation oracles), [Market regimes](regimes.md); [Tutorial 5](tutorials/05-market-regimes.md).
- Regression with autocorrelation-robust errors is `fund.attribution.ols_hac` ([Fund risk](fund-risk.md)), not in `stats`.
- Not built: generalised method of moments, multivariate GARCH (DCC, EGARCH, GJR), stochastic-volatility and particle filters, Bayesian MCMC, spectral analysis.

**`vietquant learn`.** Lessons 1 to 3 (returns, risk and drawdown, the Sharpe ratio), lesson 5 (multiple testing and the deflated Sharpe ratio) and lesson 12 (`time_series`: returns, the autocorrelation function, ARMA and stationarity, GARCH(1,1) and its half-life). Not covered: hypothesis tests and regression inference, cointegration, state-space models.

**Checkpoint.** You can test a return series for a unit root, fit and forecast a GARCH(1,1), and explain why the half-life of its shocks is imprecise.

## Stage 2: Derivatives and stochastic calculus

**Read.**

| Item | What its page says |
|---|---|
| [Shreve, *Stochastic Calculus for Finance I*](https://link.springer.com/book/10.1007/978-0-387-22527-2) | Evolved from "the first ten years of the Carnegie Mellon Professional Master's program in Computational Finance"; the first volume presents the binomial asset-pricing model as a vehicle for the concepts |
| [Joshi, *The Concepts and Practice of Mathematical Finance*](https://www.cambridge.org/gb/universitypress/subjects/mathematics/mathematical-finance/concepts-and-practice-mathematical-finance-2nd-edition) | Strengths and weaknesses of Black–Scholes, stochastic volatility, jump-diffusion and variance gamma; implementation of the LIBOR market model |
| [Wilmott, *Paul Wilmott Introduces Quantitative Finance*, 2e](https://www.wiley.com/en-us/Paul+Wilmott+Introduces+Quantitative+Finance%2C+2nd+Edition-p-9780470319581) | "an accessible introduction to the classical side of quantitative finance", futures, options and numerical methods |
| [Gatheral, *The Volatility Surface*](https://catdir.loc.gov/catdir/toc/ecip0611/2006009977.html) (contents) | Stochastic and local volatility, Heston, the implied volatility surface, jumps, volatility asymptotics, barrier options, volatility derivatives (log contract, variance swaps, VIX) |
| [Bergomi, *Stochastic Volatility Modeling*](https://www.routledge.com/Stochastic-Volatility-Modeling/Bergomi/p/book/9781482244069) | Local, stochastic, local-stochastic and multi-asset stochastic volatility, "all originating in actual trading/hedging issues" |
| [Coursera, Financial Engineering and Risk Management](https://www.coursera.org/specializations/financialengineering) | A five-course specialisation (Columbia): valuing derivatives with stochastic models, risk and optimal portfolios, back-testing trading models |

**Key concepts and formulas.**

- Geometric Brownian motion `dS_t = μ S_t dt + σ S_t dW_t` for price `S`, drift `μ`, volatility `σ` and Brownian motion `W`. Itô's lemma: `df(t,S_t) = (f_t + μ Sf_S + (1/2)σ^2 S^2 f_{SS})dt + σ Sf_S dW_t`.
- Risk-neutral pricing `V_0 = E^Q[e^{-rT} Φ(S_T)]` for payoff `Φ` and rate `r`, with `Q` from Girsanov's theorem: `dW^Q_t = dW_t + ((μ - r)/σ)dt`.
- Black–Scholes call `C = S N(d_1) - Ke^{-rT} N(d_2)`, `d_{1,2} = (ln(S/K) + (r±(1/2)σ^2)T)/(σ√T)`, strike `K`, maturity `T`, normal CDF `N`; delta `N(d_1)`; put–call parity `C - P = S - Ke^{-rT}`.
- Dupire local volatility `σ_{loc}^2(K,T) = (∂_T C + (r - q)K∂_K C + qC)/((1/2)K^2∂_{KK} C)` for dividend yield `q`. Heston: `dv_t = κ(θ - v_t)dt + ξ√v_t dW^v_t` with `d⟨W^S,W^v⟩ = ρ dt`, variance `v`, reversion `κ`, long-run variance `θ`, volatility of volatility `ξ`.
- Raw SVI total variance `w(k) = a + b{ρ(k - m) + √((k - m)^2 + s^2)}` with `k = ln(K/F)` for forward `F`.
- Variance-swap fair strike with zero rates: `K_{var} = (2/T)[∫_0^F ((P(K))/K^2)dK + ∫_F^∞ ((C(K))/K^2)dK]` for out-of-the-money put and call prices `P,C`.

**Practise in VietQuant.**

- `vietquant.derivatives`: `pricing` (Black–Scholes, implied volatility, trees, Longstaff–Schwartz), `heston`, `fourier`, `smile` (SVI, SSVI with an arbitrage report), `sabr`, `localvol`, `rough_heston`, `montecarlo`, `exotics`, `fx`. `vietquant.rates`, `vietquant.credit`, `vietquant.risk`. Docs: [Derivatives](derivatives.md), [Volatility models](volatility-models.md), [Exotic options](exotic-options.md), [Fixed income](fixed-income.md), [Credit risk](credit-risk.md), [Market risk](market-risk.md). Variance swaps: `fund.relative_value.variance_swap_fair_strike`.
- [Tutorial 13](tutorials/13-deep-hedging-and-derivatives.md) and [Tutorial 29](tutorials/29-quant-mathematics.md).
- Not built: a LIBOR market model or HJM (short-rate models only), local-stochastic-volatility and forward-variance (Bergomi) models, stochastic-volatility filters. Vietnam has no listed options, so the option stack calibrates to covered warrants ([Quant math](quant-math.md)).

**`vietquant learn`.** Lesson 13 (`stochastic_calculus`: Brownian motion, Itô's lemma, geometric Brownian motion, why drift is hard to estimate, risk-neutral pricing) and lesson 9 (`options_basics`: Black–Scholes price and delta, parity, implied volatility, VN30 futures profit and loss). Not covered: binomial trees, Greeks beyond delta, smiles, Heston, Monte Carlo variance reduction (though lesson 11 sizes a Monte Carlo run), rates and credit.

**Checkpoint.** You can derive the Black–Scholes price by risk-neutral expectation, say what changes under `P` versus `Q`, and read an implied-volatility smile.

## Stage 3: Portfolio construction and factors

**Read.**

| Item | What its page says |
|---|---|
| [Isichenko, *Quantitative Portfolio Management*](https://www.wiley.com/en-us/Quantitative+Portfolio+Management%3A+The+Art+and+Science+of+Statistical+Arbitrage-p-9781119821328) | Sourcing data, "learn patterns of asset returns from historical data, generate and combine multiple forecasts, manage risk, build a stock portfolio optimized for risk and trading costs, and execute trades" |
| [Pedersen, *Efficiently Inefficient*](https://press.princeton.edu/books/hardcover/9780691166193/efficiently-inefficient) | The key hedge fund strategies, "and why they sometimes don't" make money |
| [Ang, *Asset Management*](https://global.oup.com/us/companion.websites/9780199959327/summaries/?view=usa) (chapter summaries) | Factor theory: "Assets earn risk premiums because they are exposed to underlying factor risks"; alpha "tells us more about the set of factors used to construct that benchmark than about the skill involved in beating it" |
| [Ilmanen, *Expected Returns*](https://www.aqr.com/Insights/Research/Book/Expected-Returns-An-Investors-Guide-to-Harvesting-Market-Rewards) | Return sources across asset classes and strategy styles (value, carry, momentum), and risk factors |
| [Chan, *Quantitative Trading*, 2e](https://www.wiley.com/en-us/Quantitative+Trading%3A+How+to+Build+Your+Own+Algorithmic+Trading+Business%2C+2nd+Edition-p-9781119800064) and [*Algorithmic Trading*](https://www.wiley.com/en-us/Algorithmic+Trading%3A+Winning+Strategies+and+Their+Rationale-p-9781118460146) | Back tests with Python and R code; mean-reversion and momentum strategies and how regime changes affect them |
| [Carver, *Systematic Trading*](https://www.harriman-house.com/authors/robert-carver/systematic-trading/9780857194459) | "A complete position management framework", trading rules and position sizing |
| [Clenow, *Trading Evolved*](https://www.followingthetrend.com/trading-evolved/) | Python-based backtesting of systematic strategies |
| [Narang, *Inside the Black Box*, 3e](https://www.wiley.com/en-us/inside-the-black-box-a-simple-guide-to-systematic-investing-3rd-edition-p-9781119931904) | How quantitative and algorithmic strategies work "in non-mathematical terms", with new portfolio-optimisation approaches |

**Key concepts and formulas.**

- Mean–variance: maximise `wᵀ μ - (γ/2)wᵀ Σ w`, so `w* = γ⁻¹ Σ⁻¹ μ` without constraints; minimum variance `w = (Σ⁻¹1)/(1ᵀ Σ⁻¹1)`. Estimation error in `μ` and `Σ⁻¹` dominates, hence shrinkage, denoising and hierarchical methods.
- Factor model `r_{i,t} - r_{f,t} = α_i + Σ_k β_{ik} f_{k,t} + ε_{i,t}` with loadings `β_{ik}`, factor returns `f_k` and intercept `α_i`.
- The fundamental law of active management, `IR = IC√(BR)`, for information ratio `IR`, information coefficient `IC` and breadth `BR` (independent bets a year); implemented as `fund.sizing.fundamental_law_ir`.
- Black–Litterman: `μ_{BL} = [(τΣ)⁻¹ + Pᵀ Ω⁻¹ P]⁻¹[(τΣ)⁻¹ π + Pᵀ Ω⁻¹ q]` for equilibrium returns `π`, views `P,q` with uncertainty `Ω` and scalar `τ`.
- Risk parity: equal risk contributions `RC_i = w_i(Σ w)_i/√(wᵀ Σ w)`. Hierarchical risk parity allocates by recursive bisection of a correlation-distance tree, with no matrix inversion.
- Kelly: `f* = μ/σ^2` for a continuous-return asset and `f* = p - (1 - p)/b` for a bet with win probability `p` and odds `b`. Volatility targeting: `w_t = σ*/σ̂_t`, capped by leverage.
- Cost-aware optimisation: `max_w μᵀ w - (γ/2)wᵀ Σ w - Σ_i c_i|w_i - w_i^0|` for per-unit trading costs `c_i` and current weights `w^0`.

**Practise in VietQuant.** The [atlas, sections 5, 6 and 10](atlas.md#10-portfolio-construction) carry the formulas, evidence and runnable examples for these.

- `vietquant.portfolio`: covariance estimators (`estimate_covariance_ext`), mean–variance and scenario optimisers, `black_litterman`, `entropy_pooling`, `hierarchical_risk_parity`, `herc`, `inverse_volatility`, whole-lot allocation, enhanced indexing, `factor_zoo`, `statarb`. Docs: [Portfolio](portfolio.md), [Portfolio estimators](portfolio-estimators.md), [Rebalancing](rebalancing.md), [Top-N costs](topn-costs.md); [Tutorials 10, 24](tutorials/10-portfolio-optimization.md).
- `vietquant.fund` (factors, sizing, attribution, relative value): [Hedge fund](hedge-fund.md), [Fund risk](fund-risk.md), [Tutorial 30](tutorials/30-global-hedge-fund.md); `vietquant.fast` and `vietquant.backtest` for strategies: [Framework](framework.md), [Systematic strategies](systematic-strategies.md).
- Not built: Carver-style forecast scaling and instrument diversification multiplier, multi-period optimisation with explicit impact beyond what the atlas lists. Nested clustered optimisation exists as `portfolio.hierarchical.nco`.

**`vietquant learn`.** Lesson 8 (`portfolio`) and lesson 3, entry level; Kelly sizing is in lesson 11. Not covered: factor models, covariance estimation error, Black–Litterman, the fundamental law, costs in optimisation.

**Checkpoint.** You can explain why the sample covariance matrix makes mean–variance weights unstable, name two fixes, and size a position with a fraction of Kelly.

## Stage 4: Microstructure, execution and market making

**Read.**

| Item | What its page says |
|---|---|
| [O'Hara, *Market Microstructure Theory*](https://www.wiley.com/en-us/Market+Microstructure+Theory-p-9780631207610) | "comprehensive guide to the theoretical work in this important area of finance" |
| [Hasbrouck, *Empirical Market Microstructure*](https://library.wolfram.com/infocenter/Books/7146) | The Roll model, sequential trade models, order flow and the probability of informed trading, limit order markets, depth, trading costs, execution strategies |
| [Harris, *Trading and Exchanges*](https://global.oup.com/ushe/product/trading-and-exchanges-9780195144703) | Trading, traders, marketplaces and rules: order types, order-driven mechanisms, order anticipators, dealers |
| [Bouchaud, Bonart, Donier and Gould, *Trades, Quotes and Prices*](https://www.cambridge.org/9781107156050) | Empirical facts of markets, "all models are calibrated and evaluated using recent data from Nasdaq", optimal trading, price impact, the fragile nature of liquidity |
| [Cartea, Jaimungal and Penalva, *Algorithmic and High-Frequency Trading*](https://www.cambridge.org/9781107091146) | Models for executing large orders, market making, VWAP and other schedules, pairs, dark pools, with adverse selection |
| [Guéant, *The Financial Mathematics of Market Liquidity*](https://www.routledge.com/The-Financial-Mathematics-of-Market-Liquidity-From-Optimal-Execution-to-Market-Making/Gueant/p/book/9781498725477) | "a general modeling framework for optimal execution problems", optimal execution and market making |
| [Aldridge, *High-Frequency Trading*, 2e](https://www.wiley.com/en-us/High+Frequency+Trading%3A+A+Practical+Guide+to+Algorithmic+Strategies+and+Trading+Systems%2C+2nd+Edition-p-9781118343500) | A practical guide to HFT strategies and trading systems |
| [Kissell, *The Science of Algorithmic Trading and Portfolio Management*](https://shop.elsevier.com/books/the-science-of-algorithmic-trading-and-portfolio-management/kissell/978-0-12-401689-7) | Evaluating market impact models and assessing performance across algorithms, traders and brokers |
| Jeff Yan's threads | The [playbook](hft-playbook.md): making versus taking, markouts, latency, A/B tests |

**Key concepts and formulas.**

- Roll's effective spread `s = 2√(-Cov(Δ p_t,Δ p_{t-1}))` for trade-price changes `Δ p_t`. Kyle-type impact regression `Δ p_t = λ q_t + ε_t` for signed volume `q_t`.
- Sequential trade: the ask is `E[V|buy]` and the bid `E[V|sell]` for asset value `V`, so the spread is adverse-selection compensation.
- Weighted mid `P^w = (Q^a P^b + Q^b P^a)/(Q^a + Q^b)` for best-quote sizes `Q` and prices `P`; the micro-price is the limit of the expected future mid given the imbalance and the spread.
- Square-root impact `Δ P/P ≈ Yσ√(Q/V)` for order size `Q`, daily volume `V`, daily volatility `σ` and a constant `Y` of order one.
- Almgren–Chriss liquidation of `X` shares over `[0,T]` with temporary impact `η`: holdings `x(t) = X((sinh κ(T - t))/(sinh κ T))` with `κ ≈ √(λσ^2/η)` for risk aversion `λ`.
- Avellaneda–Stoikov and GLFT quoting with fill intensity `Λ(δ) = Ae^{-kδ}` at depth `δ`: reservation price `r = s - qγσ^2(T - t)` for inventory `q`; see [atlas, section 1](atlas.md#1-market-making-and-hft) for the formulas as implemented.
- Hawkes intensity `λ(t) = μ + Σ_{t_i<t} α e^{-β(t-t_i)}`, stationary when the branching ratio `α/β < 1`. Markout at horizon `h` of a fill at price `p` with side `s = ±1`: `m_h = s(mid_{t+h} - p)`.

**Practise in VietQuant.** The strongest part of the library; see [atlas sections 1 to 3](atlas.md#1-market-making-and-hft).

- `vietquant.optimal` (Avellaneda–Stoikov and GLFT quotes, Cartea–Jaimungal–Penalva, Almgren–Chriss, Obizhaeva–Wang, Gatheral–Schied–Slynko, square-root impact fit, microprice, queue models), `vietquant.pointprocess`, `vietquant.features.microstructure`, `vietquant.market`, and `vietquant.hft` (tick, L2 and L3 simulator with queue, latency and fee models, `markouts`, `calibrate`, `divergence`). Docs: [Market making and execution](market-making-and-execution.md), [HFT](hft.md), [HFT calibration](hft-calibration.md), [Fees and market making](market-making-fees.md), [Cross-venue market making](cross-venue.md), [Crypto alpha](crypto-alpha.md), [The HFT market-making kit](hft-kit.md); [Tutorials 6, 16, 25](tutorials/25-tick-level-backtesting.md).
- Commands: `vietquant hft run`, `validate`, `synth`, `study`, `calibrate`, `divergence`, `fees`.
- Not built: sequential-trade or probability-of-informed-trading estimators, Hasbrouck information share, dark-pool execution models; the queue-reactive simulator is illustrative and uncalibrated.

**`vietquant learn`.** Lessons 14 (`microstructure`: spread, weighted mid and micro-price, order-flow imbalance, the Roll spread), 15 (`market_making`: making versus taking, Avellaneda–Stoikov and GLFT quotes, markouts and adverse selection, fees against spread), 16 (`optimal_execution`: the square-root law and Almgren–Chriss) and 6 (the fees and rules of the Vietnamese market). Not covered: queue position and fill models, Hawkes processes, transaction-cost analysis, cross-venue making.

**Checkpoint.** You can compute a markout, say why a resting order at a wide spread can lose money, and size a quote spread for a given fee and volatility.

## Stage 5: Machine learning and research methodology

**Read.**

| Item | What its page says |
|---|---|
| [López de Prado, *Advances in Financial Machine Learning*](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086) | Structure big data for ML, "conduct research with ML algorithms on big data", and back test while "avoiding false positives" |
| [Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning*, 2e](https://link.springer.com/book/10.1007/978-0-387-84858-7) | "from supervised learning (prediction) to unsupervised learning", across medicine, biology, finance and marketing |
| [Murphy, *Probabilistic Machine Learning*](https://probml.github.io/pml-book/) | A series: the 2012 perspective, "An Introduction" (2022) and "Advanced Topics" (2023) |
| [Stanford CME 241, Foundations of Reinforcement Learning with Applications in Finance](https://web.stanford.edu/class/cme241/) | Markov decision processes, dynamic programming, reinforcement learning algorithms |
| Jeff Yan's A/B testing thread | [15 May 2023](https://threadreaderapp.com/thread/1658249121520832512.html), and the [atlas, section 13](atlas.md#13-live-experimentation-ab-tests-sequential-tests-and-bandits) |

**Key concepts and formulas.**

- Triple-barrier label for a bar `t_0`: the sign of the first barrier touched among take-profit `+uσ_{t_0}`, stop `-dσ_{t_0}` and the vertical barrier `t_0 + h`, with trailing volatility `σ_{t_0}`. Meta-labelling trains a second model to decide whether to act on a primary signal.
- Fractional differencing with weights `ω_0 = 1`, `ω_k = -ω_{k-1}((d - k + 1)/k)` for `d ∈ (0,1)`: stationarity with memory.
- Purged `k`-fold with an embargo: drop training samples whose label window overlaps a test window, plus `e` bars after each test block.
- Deflated Sharpe ratio, probability of backtest overfitting and the data-snooping tests: formulas and sources in the [atlas, section 12](atlas.md#12-validation-and-overfitting).
- Bias–variance `E[(y - f̂)^2] = bias^2 + variance + σ_ε^2`; lasso `min_β‖y - Xβ‖^2 + λ‖β‖_1`.
- Split-conformal interval `ŷ±q̂` with `q̂` the `⌈(n + 1)(1 - α)⌉/n` empirical quantile of calibration residuals: coverage at least `1 - α` under exchangeability.

**Practise in VietQuant.**

- `vietquant.features` (`triple_barrier`, `meta_labels`, `cusum_events`, `trend_scanning`, `frac_diff_ffd`, `alpha158`, the expression language): [Labels and bars](labels-and-bars.md), [Features](features.md), [Alpha158](alpha158.md), [Expressions](expressions.md); [Tutorials 4, 23, 26](tutorials/23-labels-and-meta-labeling.md).
- `vietquant.ml` (`purged_kfold`, `combinatorial_purged`, `cpcv_evaluate`, sample weights, feature importance, conformal intervals, ensembles): [Model validation](model-validation.md); [Tutorial 11](tutorials/11-ml-pipeline.md).
- `vietquant.research` (splitters, walk-forward, robustness, mining that counts its tries), `vietquant.stats.overfitting`, `vietquant.analytics` (deflated Sharpe ratio and minimum backtest length), the `Study` trial ledger, `vietquant trapbench`: [Research methods](research-methods.md), [Studies](studies.md), [Methodology](methodology.md), [Parameter search and walk-forward](optimization.md), [Trap Bench](trapbench.md); [Tutorials 18, 20, 22](tutorials/18-research-methods.md).
- `vietquant.rl` mirrors the CME 241 syllabus: [Reinforcement learning](rl.md); [Tutorials 8, 14, 15](tutorials/08-reinforcement-learning.md). Live experiments: `bot` `/ab` and `stats.sequential` ([Telegram bot](bot.md)).
- Not built: Gaussian processes, variational inference and MCMC beyond HMM, Kalman and conformal methods.

**`vietquant learn`.** Lessons 4 (look-ahead and survivorship), 5 (multiple testing), 7 (a backtest and its Research Card) and 18 (`ab_vs_simulation`: when a simulation is enough, what only a live A/B test can measure, how many blocks a live test needs), at entry level. Not covered: labelling, purged cross-validation, feature importance, ML models, conformal prediction, reinforcement learning; tutorials 11, 18, 22 and 23 are the effective course for those.

**Checkpoint.** You can build a labelled dataset with a purged split, record every trial you try, and compute what the deflated Sharpe ratio says about the best of them.

## Stage 6: Production HFT engineering

**Read.** There is no textbook in this list devoted to low-latency engineering, so the primary material is practitioner writing: Jeff Yan's threads on [Python first and a single-threaded loop](https://threadreaderapp.com/thread/1645071419724926976.html) (9 April), [latency measurement](https://threadreaderapp.com/thread/1649770610711580672.html) (22 April), [units](https://threadreaderapp.com/thread/1652778366125129729.html) (30 April) and [strict versus loose problems](https://threadreaderapp.com/thread/1674922352860094465.html) (30 June), all in the [playbook](hft-playbook.md), and the engineering chapters of the books in Stage 4.

**Key concepts and formulas.**

- Round trip latency `L_{rt} = t_{ack} - t_{send} = L_{up} + L_{match} + L_{down}` and feed delay `Δ_t = t_{recv} - t_{exch}` using the matching-engine timestamp; a clock offset between your machine and the venue is inside `Δ_t`.
- Backlog of the strategy loop, `L = λ W` (Little's law) for message rate `λ` and time in system `W`: if the service time `s` per message satisfies `λ s > 1`, the delay grows without bound. From an empty queue, a message arriving at `T` waits `(λ s − 1) T`, and the message processed at `T` is `T (1 − 1/(λ s))` old.
- Typed units: `Price[quote/base]×Size[base] = Notional[quote]`. Integer ticks and lots to avoid rounding: `p = n_{tick} τ`, `q = n_{lot}ℓ` for tick size `τ` and lot size `ℓ`.
- The 80/20 order of work: model, strategy and latency first; inventory, sizing and hedging in a simple, conservative form until the strategy earns its keep.

**Practise in VietQuant.**

- `vietquant.hft.hotpath` (integer tick and lot arithmetic, a pure-Python reference and a Rust core tested on identical seeded tapes): [Hot path](hot-path.md). `vietquant.hft` latency, fee and queue models; `hft.calibrate`; `hft.divergence`.
- `vietquant.runtime` (event bus, order management, kill switch, reconciliation, protections, recorder and replay, paper, simulated and multi-venue executors, the cross-venue maker) and `vietquant.adapters` (Hyperliquid, Binance USD-M, Coinbase, Kraken and Vietnamese brokers): [Live](live.md), [Live crypto](live-crypto.md), [Hyperliquid](hyperliquid.md), [Binance USD-M](binance-usdm.md), [Operations](operations.md), [Executors](executors.md), [Orders](orders.md); [Tutorials 12, 17, 21](tutorials/12-paper-trading.md).
- Not built: a units system with distinct price, size and notional types; a shared-memory feed-handler design; a live clock-delta plot against matching-engine timestamps.

**`vietquant learn`.** Lesson 17 (`hft_engineering`: Python first, latency measurement with matching-engine timestamps, units, strict and loose problems) and lesson 18. Not covered: the hot path, reconciliation, the kill switch, exchange adapters, deployment; the docs above and tutorials 12 and 17 are the practical material and are not graded.

**Checkpoint.** You can run a paper session, read its markouts and latency, and say which of its problems are strict and which are loose.

## Where `vietquant learn` reaches

`vietquant learn` has eighteen lessons, in Vietnamese and English ([Learn](learn.md)): ten on research hygiene and the Vietnamese market, then eight that follow this staged path. Exercises are seeded by a student id and graded by the library.

| Stage | Lessons | What they teach | What is absent |
|---|---|---|---|
| 0 Mathematics | 11 | Error of an average, Monte Carlo sizing, covariance and Cholesky, principal components, least squares, Newton, Kelly | Probability theory, convex optimisation |
| 1 Statistics and time series | 1, 2, 3, 5, 12 | Return statistics, drawdown, Sharpe, multiple testing, autocorrelation, ARMA, GARCH | Tests and regression inference, cointegration, state space |
| 2 Derivatives and stochastic calculus | 9, 13 | Brownian motion, Itô, GBM, risk-neutral pricing, option basics | Trees, smiles, Heston, rates, credit |
| 3 Portfolio and factors | 3, 8, 11 | Portfolio volatility, risk contribution, minimum variance, risk parity, volatility targeting, Kelly | Factor models, covariance estimation error, Black–Litterman, costs |
| 4 Microstructure, execution and market making | 6, 14, 15, 16 | Fees and rules, micro-price, imbalance, quotes, markouts, impact, Almgren–Chriss | Queues, Hawkes, TCA, cross-venue |
| 5 Machine learning and research methods | 4, 5, 7, 18 | Look-ahead, multiple testing, the Research Card, A/B versus simulation | Labelling, purged validation, ML models, RL |
| 6 Production engineering | 10, 17, 18 | Compliance and fees, Python first, latency, units, strict and loose problems | Hot path, reconciliation, kill switch, deployment |

The course is still an entry-level course in Stages 3 and 5, and the library under it is much deeper than the lessons.

## The tutorials by stage

The 30 [tutorials](tutorials/01-first-backtest.md) are the effective advanced course.

| Stage | Tutorials |
|---|---|
| Orientation | 1 (first backtest), 3 (write a strategy), 2 (your own data), 9 (the Vietnamese market) |
| 0 and 1 | 29 (quant mathematics on a VN30F day), 5 (market regimes), 7 (an R workflow) |
| 2 | 13 (deep hedging and derivatives), 29 |
| 3 | 10 (portfolio optimisation), 24 (portfolio risk, hierarchical allocation, whole lots), 26 (factor research with expressions), 27 (world macro data), 30 (a global hedge fund) |
| 4 | 6 (order books and market making), 25 (tick-level backtesting of a market maker), 16 (multi-agent markets) |
| 5 | 4 (feature and factor research), 11 (ML pipeline), 18 (research methods), 20 (verifiable research), 22 (parameter search and walk-forward), 23 (labels and meta-labelling), 8, 14, 15 (reinforcement learning), 19 (Studio reports), 28 (AI agents) |
| 6 | 12 (paper trading), 17 (execution, routing and deployment), 21 (stops and brackets), 25 |

## Limits of this path

- The reading lists are built from the publisher, author and course pages. No chapter was read for this page, and a book's page can overstate or understate its content.
- The path stops at the edge of what was sourced: books and courses whose pages could not be read are not listed.
- The VietQuant statuses are as of the last edit of this page; the course and the library keep growing, so check `vietquant learn list` for the lessons you actually have.
- Mastering the stages does not make a strategy profitable. The [atlas](atlas.md) shows how much of published performance decays, and the [HFT playbook](hft-playbook.md) is explicit that its quotes are opinions.
