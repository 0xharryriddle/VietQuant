"""VaR and ES backtests: hand calculations, published examples, frozen R output, size and power."""

import math
import random
from fractions import Fraction

import pytest

from vietquant.numerics import normal_ppf
from vietquant.risk.backtest import (
    BASEL_PLUS_FACTORS,
    acerbi_szekely_test,
    acerbi_szekely_z1,
    acerbi_szekely_z2,
    backtest_report,
    basel_traffic_light,
    basel_traffic_light_table,
    christoffersen_conditional_coverage,
    christoffersen_independence,
    christoffersen_pelletier_duration,
    count_violations,
    dynamic_quantile_test,
    kupiec_pof,
    kupiec_tuff,
    mcneil_frey_test,
    transition_counts,
    violation_series,
)
from vietquant.stats.conformal import kupiec_test
from vietquant.stats.distributions import chi2_sf, t_sf


def _npdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _normal_var_es(sigma, level):
    """Zero-mean normal VaR and ES: ``sigma z`` and ``sigma phi(z) / (1 - level)``."""
    z = normal_ppf(level)
    return [z * s for s in sigma], [_npdf(z) / (1.0 - level) * s for s in sigma]


def _garch_sample(n, seed):
    """GARCH(1,1) returns with their true volatilities (omega 0.05, alpha 0.15, beta 0.8)."""
    rng = random.Random(seed)
    s2 = 1.0
    rets, sig = [], []
    for _ in range(n):
        s = math.sqrt(s2)
        r = s * rng.gauss(0.0, 1.0)
        sig.append(s)
        rets.append(r)
        s2 = 0.05 + 0.15 * r * r + 0.8 * s2
    return rets, sig


def _reference_sample():
    """The series fed to R for the frozen values: a VaR that under-reacts to volatility."""
    rets, sig = _garch_sample(1000, 7)
    var = [1.6448536269514722 * (0.5 + 0.5 * s) for s in sig]
    return rets, var


def _markov_hits(n, p01, p11, rng):
    out, state = [], 0
    for _ in range(n):
        state = 1 if rng.random() < (p11 if state else p01) else 0
        out.append(state)
    return out


# ------------------------------------------------------------------------------ violations
def test_violation_series_convention_and_warm_up():
    # a violation is -return > var; a loss equal to var is not one; None entries are skipped
    rets = [0.01, -0.03, -0.02, None, -0.05, 0.00]
    var = [None, 0.02, 0.02, 0.02, 0.04, None]
    assert violation_series(rets, var) == [1, 0, 1]
    c = count_violations(rets, var, 0.99)
    assert (c.n, c.violations) == (3, 2)
    assert c.rate == pytest.approx(2 / 3, abs=1e-15)
    assert c.expected_rate == pytest.approx(0.01, abs=1e-15)
    assert c.expected == pytest.approx(0.03, abs=1e-15)


# ---------------------------------------------------------------------------------- Kupiec
def test_kupiec_pof_hand_calculation_and_wrapped_function():
    # LR = -2 ln[(1-p)^(n-x) p^x] + 2 ln[(1-x/n)^(n-x) (x/n)^x], x=20, n=252, p=0.05:
    # -2 (232 ln 0.95 + 20 ln 0.05) + 2 (232 ln(232/252) + 20 ln(20/252)) = 3.91
    x, n = 20, 252
    hand = -2.0 * (232 * math.log(0.95) + 20 * math.log(0.05)) + 2.0 * (
        232 * math.log(232 / 252) + 20 * math.log(20 / 252)
    )
    res = kupiec_pof(x, n, 0.95)
    assert res.statistic == pytest.approx(hand, abs=1e-10)
    assert round(res.statistic, 2) == 3.91
    assert res.pvalue == pytest.approx(chi2_sf(hand, 1), abs=1e-12)
    assert res.df == 1
    # same numbers as the existing function it wraps
    assert (res.statistic, res.pvalue) == kupiec_test(x, n, 1.0 - 0.95)
    # no violation: the unrestricted likelihood is 1, LR = -2 n ln(level)
    assert kupiec_pof(0, 250, 0.99).statistic == pytest.approx(-500 * math.log(0.99), abs=1e-12)


def test_kupiec_tuff_hand_calculation_and_limits():
    # LR = -2 ln[p (1-p)^(v-1)] + 2 ln[(1/v) (1-1/v)^(v-1)], p = 0.01, v = 20
    hand = -2.0 * (math.log(0.01) + 19 * math.log(0.99)) + 2.0 * (
        math.log(1 / 20) + 19 * math.log(19 / 20)
    )
    res = kupiec_tuff(20, 0.99)
    assert res.statistic == pytest.approx(hand, abs=1e-10)
    assert res.pvalue == pytest.approx(chi2_sf(hand, 1), abs=1e-12)
    # first failure exactly at the expected waiting time 1/p: the two likelihoods coincide
    assert kupiec_tuff(100, 0.99).statistic == pytest.approx(0.0, abs=1e-10)
    # failure on day one: the unrestricted likelihood is 1, LR = -2 ln p
    assert kupiec_tuff(1, 0.99).statistic == pytest.approx(-2.0 * math.log(0.01), abs=1e-10)


# --------------------------------------------------------------------------- Christoffersen
def test_christoffersen_hand_calculation():
    hits = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    # pairs: 00 x1, 01, 11, 11, 10, 00 x5, 01, 10, 00 x3
    assert transition_counts(hits) == (9, 2, 2, 2)
    ind = christoffersen_independence(hits)
    assert (ind.n00, ind.n01, ind.n10, ind.n11) == (9, 2, 2, 2)
    assert ind.pi01 == pytest.approx(2 / 11, abs=1e-15)
    assert ind.pi11 == pytest.approx(0.5, abs=1e-15)
    assert ind.pi == pytest.approx(4 / 15, abs=1e-15)
    # LR_ind = -2 ln[(1-pi)^11 pi^4] + 2 ln[(1-pi01)^9 pi01^2 (1-pi11)^2 pi11^2]
    markov = 9 * math.log(9 / 11) + 2 * math.log(2 / 11) + 4 * math.log(0.5)
    pooled = 11 * math.log(11 / 15) + 4 * math.log(4 / 15)
    assert ind.statistic == pytest.approx(2.0 * (markov - pooled), abs=1e-12)
    assert ind.pvalue == pytest.approx(chi2_sf(2.0 * (markov - pooled), 1), abs=1e-12)
    # LR_cc = -2 ln[(1-p)^11 p^4] + 2 ln[Markov likelihood], p = 0.05
    cc = christoffersen_conditional_coverage(hits, 0.95)
    null = 11 * math.log(0.95) + 4 * math.log(0.05)
    assert cc.lr_cc == pytest.approx(2.0 * (markov - null), abs=1e-12)
    assert cc.pvalue_cc == pytest.approx(chi2_sf(2.0 * (markov - null), 2), abs=1e-12)
    assert cc.lr_uc == pytest.approx(2.0 * (pooled - null), abs=1e-12)


def test_christoffersen_matches_jorion_answer_key():
    # Jorion, Value at Risk, 3rd ed., "Answer Key to End-of-Chapter Exercises", chapter 6,
    # exercise 10, read from
    # https://bpb-us-e2.wpmucdn.com/faculty.sites.uci.edu/dist/2/51/files/2018/03/VAR2006-AnswerKey.pdf
    # Exception table 244, 2 / 2, 4 (total 252), target 1%: "we find LRuc = 3.498" and
    # "LRind = 25.837".  A 253-day series with two runs of three exceptions has exactly these
    # 252 transitions.
    hits = [0] * 100 + [1, 1, 1] + [0] * 100 + [1, 1, 1] + [0] * 47
    assert transition_counts(hits) == (244, 2, 2, 4)
    cc = christoffersen_conditional_coverage(hits, 0.99)
    # the key prints three decimals; lr_uc is 3.49878 (truncated to 3.498 in print)
    assert cc.lr_uc == pytest.approx(3.498, abs=1e-3)
    assert cc.lr_ind == pytest.approx(25.837, abs=5e-4)
    assert cc.lr_cc == pytest.approx(3.498 + 25.837, abs=2e-3)


def test_conditional_coverage_identity_is_exact_for_transitions():
    rets, var = _reference_sample()
    hits = violation_series(rets, var)
    # pof="transitions": lr_cc is computed from the likelihoods directly and equals the sum
    cc = christoffersen_conditional_coverage(hits, 0.95)
    assert cc.pof == "transitions"
    assert cc.lr_cc == pytest.approx(cc.lr_uc + cc.lr_ind, abs=1e-10)
    assert cc.lr_uc == pytest.approx(kupiec_pof(sum(hits[1:]), len(hits) - 1, 0.95).statistic)
    # pof="full": the Kupiec statistic of all n observations, lr_cc defined as the sum
    full = christoffersen_conditional_coverage(hits, 0.95, pof="full")
    assert full.lr_uc == kupiec_pof(sum(hits), len(hits), 0.95).statistic
    assert full.lr_cc == full.lr_uc + full.lr_ind
    assert full.lr_ind == cc.lr_ind
    assert full.lr_uc != cc.lr_uc


def test_frozen_rugarch_and_gas_values():
    # R 4.6.2, rugarch 1.5.6: VaRTest(alpha=0.05, actual=y, VaR=-var, conf.level=0.95) and
    # VaRDurTest(alpha=0.05, actual=y, VaR=-var); GAS 0.4.3: BacktestVaR(y, -var, 0.05, Lags=4).
    # y, var = _reference_sample(), written to CSV with repr() precision.
    rets, var = _reference_sample()
    hits = violation_series(rets, var)
    assert sum(hits) == 47  # actual.exceed
    pof = kupiec_pof(47, 1000, 0.95)
    assert pof.statistic == pytest.approx(0.193175778127100, abs=1e-10)  # uc.LRstat
    assert pof.pvalue == pytest.approx(0.660286484806319, abs=1e-10)  # uc.LRp
    cc = christoffersen_conditional_coverage(hits, 0.95, pof="full")
    assert cc.lr_cc == pytest.approx(0.216063300682033, abs=1e-10)  # cc.LRstat
    assert cc.pvalue_cc == pytest.approx(0.897599186660494, abs=1e-10)  # cc.LRp
    # rugarch maximises the same profile likelihood with L-BFGS-B (b = 0.944822291918455);
    # the optimiser stops at about 1e-7 in b, the likelihood ratio agrees to 1e-8
    dur = christoffersen_pelletier_duration(hits)
    assert dur.b == pytest.approx(0.944822291918455, abs=1e-6)
    assert dur.statistic == pytest.approx(0.250693421608844, abs=1e-8)  # 2 (uLL - rLL)
    assert dur.pvalue == pytest.approx(0.616587240696763, abs=1e-8)  # LRp
    assert (dur.durations, dur.uncensored) == (48, 46)
    # GAS regresses Hit on a constant, VaR, four lags of Hit and the lagged squared return
    lagged_sq = [0.0] + [r * r for r in rets[:-1]]
    dq = dynamic_quantile_test(rets, var, 0.95, lags=4, regressors=[lagged_sq])
    assert dq.statistic == pytest.approx(7.62190898373322, abs=1e-9)  # DQ$stat
    assert dq.pvalue == pytest.approx(0.36711033572015, abs=1e-10)  # DQ$pvalue
    assert dq.df == 7


def test_christoffersen_degenerate_cases():
    # no violation: both likelihoods are 1 under 0 log 0 = 0, so LR_ind = 0 and p = 1
    quiet = christoffersen_independence([0] * 50)
    assert (quiet.statistic, quiet.pvalue) == (0.0, 1.0)
    assert quiet.pi01 == 0.0 and quiet.pi11 is None
    cc = christoffersen_conditional_coverage([0] * 50, 0.99)
    assert cc.lr_cc == pytest.approx(-2.0 * 49 * math.log(0.99), abs=1e-12)
    assert cc.lr_cc == pytest.approx(cc.lr_uc + cc.lr_ind, abs=1e-12)
    # violations but never two in a row: pi11 = 0, LR_ind = -2 ln[(1-pi)^(n00+n10) pi^n01]
    # + 2 ln[(1-pi01)^n00 pi01^n01]
    hits = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    ind = christoffersen_independence(hits)
    assert (ind.n00, ind.n01, ind.n10, ind.n11) == (5, 2, 2, 0)
    assert ind.pi11 == 0.0
    hand = 2.0 * (
        5 * math.log(5 / 7) + 2 * math.log(2 / 7) - 7 * math.log(7 / 9) - 2 * math.log(2 / 9)
    )
    assert ind.statistic == pytest.approx(hand, abs=1e-12)
    # a violation in every period: again no information about dependence
    assert christoffersen_independence([1] * 10).statistic == 0.0


def test_duration_test_exponential_likelihood_by_hand():
    # hits at days 3, 5 and 9 of 12: spells 3 (left-censored), 2, 4, 3 (right-censored).
    # Under b = 1 the rate is a = uncensored / sum(D) = 2 / 12 and
    # logL = 2 ln a - a * 12 = 2 ln(1/6) - 2.
    hits = [0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    res = christoffersen_pelletier_duration(hits)
    assert (res.durations, res.uncensored) == (4, 2)
    d, cens = [3, 2, 4, 3], [True, False, False, True]

    def loglik(a, b):
        total = 0.0
        for di, ci in zip(d, cens, strict=True):
            total -= (a * di) ** b
            if not ci:
                total += b * math.log(a) + math.log(b) + (b - 1) * math.log(di)
        return total

    assert loglik(1 / 6, 1.0) == pytest.approx(2 * math.log(1 / 6) - 2.0, abs=1e-12)
    # the reported (a, b) is the maximiser: the statistic is the likelihood ratio at that point
    # and no nearby point has a higher likelihood
    best = loglik(res.a, res.b)
    assert res.statistic == pytest.approx(2.0 * (best - loglik(1 / 6, 1.0)), abs=1e-9)
    for da, db in ((1.01, 1.0), (0.99, 1.0), (1.0, 1.01), (1.0, 0.99)):
        assert loglik(res.a * da, res.b * db) < best


def test_duration_test_refuses_samples_without_an_interior_maximum():
    # One complete spell D and no censored spell: with the rate profiled out (a = 1 / D) the
    # log-likelihood is b ln a + ln b + (b - 1) ln D - (a D)^b = ln b - ln D - 1, which grows
    # without bound in b.  Any statistic would be 2 ln(upper bound), so the test must refuse.
    with pytest.raises(ValueError, match="two complete durations"):
        christoffersen_pelletier_duration([1] + [0] * 248 + [1])
    # two violations in the interior: one complete spell and two censored ones
    with pytest.raises(ValueError, match="two complete durations"):
        christoffersen_pelletier_duration([0] * 50 + [1] + [0] * 100 + [1] + [0] * 98)
    # equally spaced violations: the score is positive on the whole range, shape on the bound
    with pytest.raises(ValueError, match="on the bound"):
        christoffersen_pelletier_duration([0, 0, 0, 1] * 10)
    # backtest_report records the reason instead of reporting a p-value
    rets = [-0.2] + [0.01] * 248 + [-0.2]
    rep = backtest_report(rets, [0.05 + 0.0001 * (i % 7) for i in range(250)], 0.99)
    assert rep.duration is None
    reasons = dict(rep.skipped)
    assert "two complete durations" in reasons["christoffersen_pelletier_duration"]
    assert "christoffersen_pelletier_duration" not in [r[0] for r in rep.rows()]


def test_duration_test_null_rejection_rate_at_99_percent():
    # Seeded simulation: independent Bernoulli(0.01) hits, 250 days, random.Random(0).
    # Over the first 4000 samples the test can be run on 1788 (the others have fewer than two
    # complete spells or a shape on the bound) and rejects 166 of those at 5%: 9.3%.  With
    # 20,000 samples the rate is 9.96% (888 of 8912).  The asymptotic chi-square is liberal
    # with three to five violations, but nothing comes from the search bound any more: before
    # the fix samples with exactly two violations rejected 36.7% of the time.
    rng = random.Random(0)
    ran = rejected = 0
    for _ in range(4000):
        hits = [1 if rng.random() < 0.01 else 0 for _ in range(250)]
        try:
            res = christoffersen_pelletier_duration(hits)
        except ValueError:
            continue
        assert 0.001 < res.b < 10.0 and res.uncensored >= 2
        ran += 1
        rejected += res.pvalue < 0.05
    assert (ran, rejected) == (1788, 166)


def test_dynamic_quantile_constant_only_closed_form():
    # with only a constant the projection of Hit is its mean: DQ = n mean(Hit)^2 / (p (1-p))
    rets, var = _reference_sample()
    n, x, p = 1000, 47, 0.05
    res = dynamic_quantile_test(rets, var, 0.95, lags=0, include_var=False)
    assert res.statistic == pytest.approx(n * (x / n - p) ** 2 / (p * (1 - p)), abs=1e-10)
    assert res.df == 1
    # default specification: constant, four lags and the VaR
    assert dynamic_quantile_test(rets, var, 0.95).df == 6


# ----------------------------------------------------------------------------- size and power
def test_size_under_a_correct_model():
    # 400 independent Bernoulli(0.05) hit series of 500 days; every test at the 5% level.
    # Binomial standard error of a rejection rate: sqrt(0.05 * 0.95 / 400) = 0.0109.  The
    # tolerance is 3 standard errors plus 0.02 for the finite-sample distortion of the
    # asymptotic chi-square laws (the count statistics are discrete; with 25 expected hits
    # the independence test is undersized and the duration test oversized by about that much).
    rng = random.Random(11)
    reps, n, level = 400, 500, 0.95
    rejections = dict.fromkeys(("pof", "tuff", "ind", "cc", "duration", "dq"), 0)
    for _ in range(reps):
        hits = [1 if rng.random() < 0.05 else 0 for _ in range(n)]
        rets = [-2.0 if h else 1.0 for h in hits]
        var = [1.0 + 0.5 * rng.random() for _ in hits]
        assert violation_series(rets, var) == hits
        cc = christoffersen_conditional_coverage(hits, level)
        rejections["pof"] += kupiec_pof(sum(hits), n, level).pvalue < 0.05
        rejections["tuff"] += kupiec_tuff(hits.index(1) + 1, level).pvalue < 0.05
        rejections["ind"] += cc.pvalue_ind < 0.05
        rejections["cc"] += cc.pvalue_cc < 0.05
        rejections["duration"] += christoffersen_pelletier_duration(hits).pvalue < 0.05
        rejections["dq"] += dynamic_quantile_test(rets, var, level).pvalue < 0.05
    se = math.sqrt(0.05 * 0.95 / reps)
    for name, count in rejections.items():
        assert abs(count / reps - 0.05) <= 3.0 * se + 0.02, (name, count / reps)


def test_power_under_clustered_violations():
    # first-order Markov hits with the right unconditional rate (5%) but P(hit | hit) = 0.5:
    # the independence-type tests must reject nearly always, while coverage alone is not the
    # problem.  100 replications of 500 days.
    rng = random.Random(12)
    reps, n, level = 100, 500, 0.95
    p11 = 0.5
    p01 = 0.05 * (1.0 - p11) / 0.95  # stationary probability 0.05
    rejections = dict.fromkeys(("ind", "cc", "duration", "dq"), 0)
    for _ in range(reps):
        hits = _markov_hits(n, p01, p11, rng)
        rets = [-2.0 if h else 1.0 for h in hits]
        var = [1.0 + 0.5 * rng.random() for _ in hits]
        cc = christoffersen_conditional_coverage(hits, level)
        rejections["ind"] += cc.pvalue_ind < 0.05
        rejections["cc"] += cc.pvalue_cc < 0.05
        rejections["duration"] += christoffersen_pelletier_duration(hits).pvalue < 0.05
        rejections["dq"] += dynamic_quantile_test(rets, var, level).pvalue < 0.05
    for name, count in rejections.items():
        assert count / reps >= 0.85, (name, count / reps)


# ------------------------------------------------------------------------------ traffic light
def test_traffic_light_reproduces_bcbs_tables():
    table = basel_traffic_light_table()
    # BCBS (January 1996), Table 2: cumulative probabilities in percent for 0..10 exceptions.
    # Read from https://www.bis.org/publications/199601-standards-supervisory-framework-use-backtesting-conjunction-internal-models-approach-market-risk-capital.pdf
    cumulative = [8.11, 28.58, 54.32, 75.81, 89.22, 95.88, 98.63, 99.60, 99.89, 99.97, 99.99]
    assert [round(100 * r.cumulative_probability, 2) for r in table] == cumulative
    # BCBS (1996), Table 1, coverage = 99%, column "exact" in percent
    exact = [8.1, 20.5, 25.7, 21.5, 13.4, 6.7, 2.7, 1.0, 0.3, 0.1, 0.0]
    assert [round(100 * r.probability, 1) for r in table] == exact
    # Table 2 zones: green 0-4, yellow 5-9, red 10 or more, with the plus factors
    assert [r.zone for r in table] == ["green"] * 5 + ["yellow"] * 5 + ["red"]
    assert [r.plus_factor for r in table] == [0.0] * 5 + [0.40, 0.50, 0.65, 0.75, 0.85, 1.00]
    assert BASEL_PLUS_FACTORS == {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}
    # Table 1, "type 1" for a cut-off of five or more exceptions: 10.8%
    assert round(100 * (1.0 - table[4].cumulative_probability), 1) == 10.8
    for k in range(13):
        light = basel_traffic_light(k)
        assert light.zone == ("green" if k <= 4 else "yellow" if k <= 9 else "red")
        assert (light.yellow_start, light.red_start) == (5, 10)
    assert basel_traffic_light(7).plus_factor == 0.65
    assert basel_traffic_light(12).plus_factor == 1.0
    assert basel_traffic_light(12).cumulative_probability > 0.99999


def test_traffic_light_other_sample_sizes_use_the_binomial_cdf():
    # independent binomial CDF with exact integer coefficients
    def cdf(k, n, p):
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    for n, level in ((500, 0.99), (125, 0.99), (250, 0.975)):
        p = 1.0 - level
        yellow = next(k for k in range(1, n + 1) if cdf(k, n, p) >= 0.95)
        red = next(k for k in range(1, n + 1) if cdf(k, n, p) >= 0.9999)
        light = basel_traffic_light(yellow, n, level)
        assert (light.yellow_start, light.red_start) == (yellow, red)
        assert light.zone == "yellow"
        assert light.cumulative_probability == pytest.approx(cdf(yellow, n, p), abs=1e-12)
        # the Committee tabulated yellow plus factors only for 250 observations at 99%
        assert light.plus_factor is None
        assert basel_traffic_light(yellow - 1, n, level).zone == "green"
        assert basel_traffic_light(red, n, level).zone == "red"
        assert basel_traffic_light(red - 1, n, level).zone == "yellow"
        table = basel_traffic_light_table(n, level)
        assert len(table) == red + 1 and table[-1].zone == "red"
    # very short sample: 0.99^3 > 0.95, but zero violations stay green
    assert basel_traffic_light(0, 3, 0.99).zone == "green"


def test_traffic_light_boundaries_match_exact_arithmetic():
    # exact binomial sums with fractions: the boundaries are "equals or exceeds" 95% and 99.99%
    def exact_starts(n, level):
        p = 1 - Fraction(level)
        total = Fraction(0)
        yellow = red = None
        for k in range(n + 1):
            total += math.comb(n, k) * p**k * (1 - p) ** (n - k)
            if k and yellow is None and total >= Fraction(95, 100):
                yellow = k
            if k and red is None and total >= Fraction(9999, 10000):
                red = k
        return yellow, red

    # F(3) for n = 4, p = 1/10 is 1 - 10^-4 = 9999/10000 exactly: red starts at 3, while the
    # float sum is 0.9998999999999997.  F(1) for n = 2, p = 1/100 is the same number.
    assert exact_starts(4, "0.9") == (2, 3)
    assert exact_starts(2, "0.99") == (1, 1)
    light = basel_traffic_light(3, 4, 0.9)
    assert (light.zone, light.yellow_start, light.red_start) == ("red", 2, 3)
    assert light.plus_factor == 1.0
    assert basel_traffic_light(1, 2, 0.99).zone == "red"
    assert [r.zone for r in basel_traffic_light_table(4, 0.9)] == [
        "green",
        "green",
        "yellow",
        "red",
    ]
    for level in ("0.9", "0.95", "0.975", "0.99"):
        for n in (*range(1, 41), 100, 250, 500):
            got = basel_traffic_light(0, n, float(level))
            assert (got.yellow_start, got.red_start) == exact_starts(n, level), (n, level)


# ------------------------------------------------------------------------- expected shortfall
def test_z1_z2_near_zero_under_the_correct_model_and_negative_when_es_understated():
    level = 0.975
    rng = random.Random(5)
    n = 20000
    sigma = [0.01 * (1.0 + 0.5 * math.sin(i / 50.0)) for i in range(n)]
    rets = [s * rng.gauss(0.0, 1.0) for s in sigma]
    var, es = _normal_var_es(sigma, level)
    # standard errors under the model: Z2 about 1 / sqrt(n (1-level)) = 0.045; Z1 about
    # sd(L/ES | violation) / sqrt(n (1-level)) = 0.17 / 22 = 0.008.  Bounds are 3 SE.
    assert abs(acerbi_szekely_z2(rets, var, es, level)) < 0.135
    assert abs(acerbi_szekely_z1(rets, var, es)) < 0.024
    # ES forecast 20% too small with the VaR right: E[Z1] = E[Z2] = 1 - 1/0.8 = -0.25
    low = [0.8 * e for e in es]
    assert acerbi_szekely_z1(rets, var, low) == pytest.approx(-0.25, abs=0.03)
    assert acerbi_szekely_z2(rets, var, low, level) == pytest.approx(-0.25, abs=0.17)
    # hand value on three periods: violations at t=0 and t=2
    z1 = acerbi_szekely_z1([-3.0, 1.0, -2.5], [2.0, 2.0, 2.0], [2.5, 2.5, 2.0])
    assert z1 == pytest.approx((-3.0 / 2.5 - 2.5 / 2.0) / 2 + 1.0, abs=1e-15)
    z2 = acerbi_szekely_z2([-3.0, 1.0, -2.5], [2.0, 2.0, 2.0], [2.5, 2.5, 2.0], 0.9)
    assert z2 == pytest.approx((-3.0 / 2.5 - 2.5 / 2.0) / (3 * 0.1) + 1.0, abs=1e-12)
    # no violation: Z2 is 1 and Z1 is undefined
    assert acerbi_szekely_z2([1.0, 1.0], [2.0, 2.0], [2.5, 2.5], 0.9) == 1.0
    with pytest.raises(ValueError, match="no violation"):
        acerbi_szekely_z1([1.0, 1.0], [2.0, 2.0], [2.5, 2.5])


def test_z2_critical_value_matches_acerbi_szekely():
    # Acerbi and Szekely (2014), MSCI research paper, Table 4: 5% significance threshold of Z2
    # for Gaussian returns with location 0 is -0.70 (T = 250, alpha = 2.5%).  Read from
    # https://www.msci.com/documents/10199/22aa9922-f874-4060-b77a-0f0e267a489b
    # 2000 simulated normal years (seed 3) give -0.715; the 5% quantile has a Monte Carlo error
    # of about 0.02, tolerance 0.05.
    level = 0.975
    var, es = _normal_var_es([1.0] * 250, level)
    rng = random.Random(3)
    sims = sorted(
        acerbi_szekely_z2([rng.gauss(0.0, 1.0) for _ in range(250)], var, es, level)
        for _ in range(2000)
    )
    assert sims[100] == pytest.approx(-0.70, abs=0.05)


def test_acerbi_szekely_test_size_power_and_model_inputs():
    level, n = 0.95, 100
    sigma = [1.0 + 0.5 * math.sin(i / 7.0) for i in range(n)]
    var, es = _normal_var_es(sigma, level)
    # size: 200 samples from the model, test at 10%.  SE = sqrt(0.1 * 0.9 / 200) = 0.021;
    # the Monte Carlo p-value with 99 paths is exact, tolerance 3 SE.
    rng = random.Random(21)
    reps = 200
    rejected = 0
    for i in range(reps):
        rets = [s * rng.gauss(0.0, 1.0) for s in sigma]
        res = acerbi_szekely_test(rets, var, es, level, sigma=sigma, n_sims=99, seed=i)
        rejected += res.pvalue <= 0.10
    assert abs(rejected / reps - 0.10) <= 3.0 * math.sqrt(0.1 * 0.9 / reps)
    # power: true volatility 40% above the forecast
    rets = [1.4 * s * rng.gauss(0.0, 1.0) for s in sigma]
    z2 = acerbi_szekely_test(rets, var, es, level, sigma=sigma, n_sims=499, seed=1)
    assert z2.statistic == "z2" and z2.value < -0.7 and z2.pvalue < 0.02
    assert z2.value == acerbi_szekely_z2(rets, var, es, level)
    assert (z2.n, z2.violations, z2.n_sims) == (n, sum(violation_series(rets, var)), 499)
    z1 = acerbi_szekely_test(rets, var, es, level, statistic="z1", sigma=sigma, n_sims=499, seed=1)
    assert z1.value == acerbi_szekely_z1(rets, var, es)
    assert z1.n_sims <= 499  # paths without a violation are dropped
    # a callable sampler that draws the same normal model gives the same result
    same = acerbi_szekely_test(
        rets,
        var,
        es,
        level,
        sampler=lambda r: [s * r.gauss(0.0, 1.0) for s in sigma],
        n_sims=499,
        seed=1,
    )
    assert same == z2
    # deterministic in the seed
    assert acerbi_szekely_test(rets, var, es, level, sigma=sigma, n_sims=499, seed=1) == z2
    # unit-variance Student-t innovations put more mass in the far tail, so the same
    # observation is less extreme under t(3) than under the normal model
    heavy = acerbi_szekely_test(
        rets, var, es, level, sigma=sigma, innovations="t", df=3.0, n_sims=499, seed=1
    )
    assert heavy.pvalue > z2.pvalue
    # with a very large df the t model is the normal model up to simulation noise
    near = acerbi_szekely_test(
        rets, var, es, level, sigma=sigma, innovations="t", df=1e6, n_sims=499, seed=1
    )
    assert near.pvalue == pytest.approx(z2.pvalue, abs=0.02)
    # a model with a negative mean expects larger losses: the same sample is less extreme
    shifted = acerbi_szekely_test(rets, var, es, level, sigma=sigma, mean=-0.5, n_sims=499, seed=1)
    assert shifted.pvalue > z2.pvalue


def test_mcneil_frey_bootstrap_against_t_test():
    level, n = 0.975, 4000
    sigma = [1.0 + 0.5 * math.sin(i / 7.0) for i in range(n)]
    var, es = _normal_var_es(sigma, level)
    rng = random.Random(8)
    rets = [s * rng.gauss(0.0, 1.0) for s in sigma]
    res = mcneil_frey_test(rets, var, es, sigma=sigma)
    k = sum(violation_series(rets, var))
    assert (res.n_exceedances, res.n_boot) == (k, 2000)
    # independent oracle: the one-sided Student-t p-value of the same t-ratio.  With about 100
    # residuals the bootstrap-t and the t-test agree up to the bootstrap error
    # sqrt(0.2 / 2000) = 0.01 and a skewness correction; tolerance 0.04.
    assert res.pvalue == pytest.approx(t_sf(res.statistic, k - 1), abs=0.04)
    assert res.pvalue > 0.05
    # hand check of the residual mean and t-ratio
    resid = [(-r - e) / s for r, v, e, s in zip(rets, var, es, sigma, strict=True) if -r > v]
    mean = sum(resid) / k
    sd = math.sqrt(sum((x - mean) ** 2 for x in resid) / (k - 1))
    assert res.mean_residual == pytest.approx(mean, abs=1e-12)
    assert res.statistic == pytest.approx(mean / (sd / math.sqrt(k)), abs=1e-10)
    # ES understated by 10%: positive residual mean, rejected
    low = mcneil_frey_test(rets, var, [0.9 * e for e in es], sigma=sigma)
    assert low.mean_residual > 0.0 and low.pvalue < 0.01
    # the t-ratio does not depend on a constant scale: sigma = 2 everywhere gives the same test
    plain = mcneil_frey_test(rets, var, es)
    scaled = mcneil_frey_test(rets, var, es, sigma=[2.0] * n)
    assert scaled.statistic == pytest.approx(plain.statistic, rel=1e-12)
    assert scaled.pvalue == plain.pvalue
    assert scaled.mean_residual == pytest.approx(plain.mean_residual / 2.0, rel=1e-12)


# ------------------------------------------------------------------------------------- report
def test_backtest_report_runs_the_applicable_tests():
    level = 0.975
    rets, sigma = _garch_sample(600, 4)
    var, es = _normal_var_es(sigma, level)
    # None warm-up entries are skipped like in fund.risk.var_series
    var[:20] = [None] * 20
    rep = backtest_report(rets, var, level, es=es, sigma=sigma, n_sims=200, n_boot=300, seed=2)
    hits = violation_series(rets, var)
    assert rep.counts == count_violations(rets, var, level)
    assert rep.counts.n == 580
    assert rep.pof == kupiec_pof(sum(hits), 580, level)
    assert rep.tuff == kupiec_tuff(hits.index(1) + 1, level)
    assert rep.conditional_coverage == christoffersen_conditional_coverage(hits, level)
    assert rep.duration == christoffersen_pelletier_duration(hits)
    assert rep.dynamic_quantile == dynamic_quantile_test(rets, var, level)
    assert rep.traffic_light == basel_traffic_light(sum(hits), 580, level)
    kwargs = {"sigma": sigma, "n_sims": 200, "seed": 2}
    assert rep.z2 == acerbi_szekely_test(rets, var, es, level, **kwargs)
    assert rep.z1 == acerbi_szekely_test(rets, var, es, level, statistic="z1", **kwargs)
    assert rep.mcneil_frey == mcneil_frey_test(rets, var, es, sigma=sigma, n_boot=300, seed=2)
    assert rep.skipped == ()
    rows = rep.rows()
    assert [r[0] for r in rows] == [
        "violations",
        "basel_traffic_light",
        "kupiec_pof",
        "kupiec_tuff",
        "christoffersen_independence",
        "christoffersen_conditional_coverage",
        "christoffersen_pelletier_duration",
        "dynamic_quantile",
        "acerbi_szekely_z1",
        "acerbi_szekely_z2",
        "mcneil_frey",
    ]
    assert rows[2][1:3] == (rep.pof.statistic, rep.pof.pvalue)
    assert all(len(r) == 4 for r in rows)
    # the correct model is not rejected at 1% by any test on this sample
    assert all(r[2] is None or r[2] > 0.01 for r in rows)
    # a callable sampler for the same model gives the same Acerbi-Szekely results
    kept = [s for s, v in zip(sigma, var, strict=True) if v is not None]
    by_sampler = backtest_report(
        rets,
        var,
        level,
        es=es,
        sampler=lambda r: [s * r.gauss(0.0, 1.0) for s in kept],
        n_sims=200,
        n_boot=300,
        seed=2,
    )
    assert (by_sampler.z1, by_sampler.z2) == (rep.z1, rep.z2)


def test_backtest_report_skips_tests_that_do_not_apply():
    # no violation and a constant VaR: only counts, traffic light, POF and Christoffersen run
    rep = backtest_report([0.01, -0.01] * 30, [0.05] * 60, 0.99)
    assert rep.counts.violations == 0
    assert rep.tuff is None and rep.duration is None and rep.dynamic_quantile is None
    assert rep.z1 is None and rep.z2 is None and rep.mcneil_frey is None
    assert rep.conditional_coverage.lr_ind == 0.0
    assert [name for name, _ in rep.skipped] == [
        "kupiec_tuff",
        "christoffersen_pelletier_duration",
        "dynamic_quantile",
        "expected_shortfall_tests",
    ]
    assert [r[0] for r in rep.rows()] == [
        "violations",
        "basel_traffic_light",
        "kupiec_pof",
        "christoffersen_independence",
        "christoffersen_conditional_coverage",
    ]
    # ES forecasts without a model: McNeil-Frey can run, Acerbi-Szekely cannot
    rets = [0.01, -0.08, 0.01, -0.09, 0.02] * 12
    rep = backtest_report(rets, [0.05] * 60, 0.9, es=[0.07] * 60, n_boot=100)
    assert rep.mcneil_frey is not None and rep.z2 is None
    assert ("acerbi_szekely", "no model: give sampler or sigma") in rep.skipped
    # the model never produces a violation of this VaR (8 volatilities): Z1 cannot be simulated
    # and is skipped with the reason; Z2 still runs
    rng = random.Random(1)
    rets = [rng.gauss(0.0, 0.01) for _ in range(250)]
    rets[100] = -0.2
    rep = backtest_report(rets, [0.08] * 250, 0.99, es=[0.09] * 250, sigma=[0.01] * 250, n_sims=200)
    assert rep.z1 is None and rep.z2 is not None
    assert dict(rep.skipped)["acerbi_szekely_z1"].startswith("no simulated path has a violation")
    assert "acerbi_szekely_z1" not in [r[0] for r in rep.rows()]


def test_dynamic_quantile_without_violations_and_without_lags():
    # lags=0 and no violation: Hit is the constant -p.  With the constant as only regressor the
    # projection is Hit itself: DQ = n p^2 / (p (1 - p)) = n p / (1 - p) = 40 * 0.1 / 0.9
    rets = [0.01] * 40
    res = dynamic_quantile_test(rets, [0.02] * 40, 0.9, lags=0, include_var=False)
    assert res.statistic == pytest.approx(40 * 0.1 / 0.9, abs=1e-10)
    # a varying VaR adds a column that cannot improve the fit of a constant
    var = [0.02 + 0.001 * (i % 5) for i in range(40)]
    with_var = dynamic_quantile_test(rets, var, 0.9, lags=0)
    assert with_var.statistic == pytest.approx(40 * 0.1 / 0.9, abs=1e-9)
    assert with_var.df == 2
    # with a lag of Hit the regressors are collinear
    with pytest.raises(ValueError, match="collinear"):
        dynamic_quantile_test(rets, var, 0.9, lags=1)


# ------------------------------------------------------------------------------- validation
def test_sign_convention_errors():
    rets = [0.01, -0.02, 0.005, -0.03]
    with pytest.raises(ValueError, match="var must be positive"):
        violation_series(rets, [0.02, -0.02, 0.02, 0.02])
    with pytest.raises(ValueError, match="var must be positive"):
        count_violations(rets, [0.02, 0.0, 0.02, 0.02], 0.99)
    with pytest.raises(ValueError, match="es must be positive"):
        acerbi_szekely_z2(rets, [0.02] * 4, [0.03, -0.03, 0.03, 0.03], 0.99)
    with pytest.raises(ValueError, match="equal length"):
        violation_series(rets, [0.02] * 3)
    with pytest.raises(ValueError, match="equal length"):
        acerbi_szekely_z1(rets, [0.02] * 4, [0.03] * 5)
    with pytest.raises(ValueError, match="equal length"):
        backtest_report(rets, [0.02] * 5, 0.99)
    with pytest.raises(ValueError, match="finite"):
        violation_series([0.01, math.nan], [0.02, 0.02])
    with pytest.raises(ValueError, match="scored periods"):
        violation_series([0.01, 0.02], [None, None])


@pytest.mark.parametrize("level", [0.5, 0.05, 1.0, 1.5, math.nan])
def test_level_must_be_a_coverage_level(level):
    rets, var = [0.01, -0.03, 0.0], [0.02, 0.02, 0.02]
    with pytest.raises(ValueError, match="level must be"):
        count_violations(rets, var, level)
    with pytest.raises(ValueError, match="level must be"):
        kupiec_pof(1, 100, level)
    with pytest.raises(ValueError, match="level must be"):
        kupiec_tuff(3, level)
    with pytest.raises(ValueError, match="level must be"):
        christoffersen_conditional_coverage([0, 1, 0], level)
    with pytest.raises(ValueError, match="level must be"):
        dynamic_quantile_test(rets, var, level)
    with pytest.raises(ValueError, match="level must be"):
        basel_traffic_light(1, 250, level)
    with pytest.raises(ValueError, match="level must be"):
        basel_traffic_light_table(250, level)
    with pytest.raises(ValueError, match="level must be"):
        acerbi_szekely_z2(rets, var, [0.03] * 3, level)
    with pytest.raises(ValueError, match="level must be"):
        backtest_report(rets, var, level)


def test_argument_errors():
    with pytest.raises(ValueError, match="exceptions must be an integer"):
        kupiec_pof(11, 10, 0.99)
    with pytest.raises(ValueError, match="first_violation"):
        kupiec_tuff(0, 0.99)
    with pytest.raises(ValueError, match="hits must contain only 0 and 1"):
        transition_counts([0, 2, 1])
    with pytest.raises(ValueError, match="hits needs at least 2"):
        christoffersen_independence([1])
    with pytest.raises(ValueError, match="pof must be"):
        christoffersen_conditional_coverage([0, 1, 0], 0.99, pof="other")
    with pytest.raises(ValueError, match="at least two violations"):
        christoffersen_pelletier_duration([0, 1, 0, 0])
    with pytest.raises(ValueError, match="at least two complete durations"):
        christoffersen_pelletier_duration([0, 1, 0, 1, 0])
    with pytest.raises(ValueError, match="violations must be an integer"):
        basel_traffic_light(251, 250)
    with pytest.raises(ValueError, match="n must be"):
        basel_traffic_light_table(0)
    rets = [0.01, -0.03, 0.0, -0.04, 0.02, 0.01, -0.05, 0.0, 0.01, -0.01] * 3
    var = [0.02 + 0.001 * (i % 5) for i in range(30)]
    es = [1.3 * v for v in var]
    with pytest.raises(ValueError, match="lags must be"):
        dynamic_quantile_test(rets, var, 0.9, lags=-1)
    with pytest.raises(ValueError, match="scored periods for the DQ test"):
        dynamic_quantile_test(rets[:8], var[:8], 0.9)
    with pytest.raises(ValueError, match="collinear"):
        dynamic_quantile_test(rets, [0.02] * 30, 0.9)
    with pytest.raises(ValueError, match="collinear"):
        dynamic_quantile_test([0.01] * 30, var, 0.9)
    with pytest.raises(ValueError, match="equal length"):
        dynamic_quantile_test(rets, var, 0.9, regressors=[[0.0] * 29])
    with pytest.raises(ValueError, match="exactly one of sampler and sigma"):
        acerbi_szekely_test(rets, var, es, 0.9)
    with pytest.raises(ValueError, match="statistic must be"):
        acerbi_szekely_test(rets, var, es, 0.9, statistic="z3", sigma=var)
    with pytest.raises(ValueError, match="n_sims must be"):
        acerbi_szekely_test(rets, var, es, 0.9, sigma=var, n_sims=5)
    with pytest.raises(ValueError, match="sigma must be positive"):
        acerbi_szekely_test(rets, var, es, 0.9, sigma=[0.0] * 30)
    with pytest.raises(ValueError, match="df must be"):
        acerbi_szekely_test(rets, var, es, 0.9, sigma=var, innovations="t", df=2.0)
    with pytest.raises(ValueError, match="df is only used"):
        acerbi_szekely_test(rets, var, es, 0.9, sigma=var, df=5.0)
    with pytest.raises(ValueError, match="innovations must be"):
        acerbi_szekely_test(rets, var, es, 0.9, sigma=var, innovations="laplace")
    with pytest.raises(ValueError, match="mean must be"):
        acerbi_szekely_test(rets, var, es, 0.9, sigma=var, mean=math.inf)
    with pytest.raises(ValueError, match="sampler must return 30 values"):
        acerbi_szekely_test(rets, var, es, 0.9, sampler=lambda rng: [0.0] * 3)
    with pytest.raises(ValueError, match="no violation"):
        acerbi_szekely_test([0.01] * 30, var, es, 0.9, statistic="z1", sigma=var)
    with pytest.raises(ValueError, match="at least two violations"):
        mcneil_frey_test([0.01] * 30, var, es)
    with pytest.raises(ValueError, match="n_boot must be"):
        mcneil_frey_test(rets, var, es, n_boot=1)
    with pytest.raises(ValueError, match="all equal"):
        mcneil_frey_test([-0.05, -0.05, 0.01], [0.02] * 3, [0.03] * 3)
    with pytest.raises(ValueError, match="at most one of sampler and sigma"):
        backtest_report(rets, var, 0.9, es=es, sigma=var, sampler=lambda rng: rets)
    with pytest.raises(ValueError, match="sampler is only used with es"):
        backtest_report(rets, var, 0.9, sampler=lambda rng: rets)
    with pytest.raises(ValueError, match="dq_lags must be"):
        backtest_report(rets, var, 0.9, dq_lags=1.5)
