from __future__ import annotations

import math
import random

import pytest

from vietquant.stats import GarchModel, fit_garch


def simulate_garch(n, omega=2e-6, alpha=0.08, beta=0.90, mu=3e-4, seed=1, t_df=None):
    rng = random.Random(seed)
    s2 = omega / (1 - alpha - beta)
    out = []
    for _ in range(n):
        z = rng.gauss(0, 1)
        if t_df:  # unit-variance Student t
            z = z / math.sqrt(rng.gammavariate(t_df / 2, 2) / t_df) * math.sqrt((t_df - 2) / t_df)
        e = math.sqrt(s2) * z
        out.append(mu + e)
        s2 = omega + alpha * e * e + beta * s2
    return out


@pytest.fixture(scope="module")
def returns():
    return simulate_garch(4000)


@pytest.fixture(scope="module")
def model(returns):
    return fit_garch(returns)


def test_fit_recovers_simulated_parameters(model):
    assert isinstance(model, GarchModel)
    assert model.alpha == pytest.approx(0.08, abs=0.04)
    assert model.beta == pytest.approx(0.90, abs=0.05)
    assert model.persistence == pytest.approx(0.98, abs=0.02)
    assert model.mu == pytest.approx(3e-4, abs=6e-4)
    assert model.unconditional_vol == pytest.approx(math.sqrt(2e-6 / 0.02), rel=0.35)
    assert model.half_life == pytest.approx(math.log(0.5) / math.log(model.persistence))
    assert model.omega > 0 and model.alpha >= 0 and model.beta >= 0 and model.persistence < 1
    assert model.dist == "normal" and model.nu is None and model.n_obs == 4000


def test_mle_beats_perturbed_parameters(returns, model):
    def loglik(omega, alpha, beta, mu):
        s2 = omega / (1 - alpha - beta)
        total = 0.0
        for r in returns:
            e = r - mu
            total -= 0.5 * (math.log(2 * math.pi) + math.log(s2) + e * e / s2)
            s2 = omega + alpha * e * e + beta * s2
        return total

    best = loglik(model.omega, model.alpha, model.beta, model.mu)
    assert best == pytest.approx(model.loglik, rel=1e-9)
    for k, da, db in ((1.5, 0, 0), (0.6, 0, 0), (1, -0.02, 0), (1, 0, -0.02), (1, 0.02, -0.02)):
        assert loglik(model.omega * k, model.alpha + da, model.beta + db, model.mu) < best
    assert loglik(model.omega, model.alpha - 0.02, model.beta + 0.02, model.mu) < best


def test_no_mean_fit_pins_mu_to_zero(returns):
    m = fit_garch(returns, mean=False)
    assert m.mu == 0.0 and m.persistence == pytest.approx(0.98, abs=0.03)


def test_student_t_fit_detects_fat_tails_and_normal_does_not():
    heavy = fit_garch(simulate_garch(3000, seed=4, t_df=5), dist="t")
    assert heavy.dist == "t" and 3.0 < heavy.nu < 12.0
    gaussian = fit_garch(simulate_garch(3000, seed=4), dist="t")
    assert gaussian.nu > 15.0


def test_filter_is_causal_one_step_ahead_and_tracks_true_volatility(returns, model):
    sigma = model.filter(returns)
    assert len(sigma) == len(returns)
    assert sigma[0] == pytest.approx(model.unconditional_vol)
    e0 = returns[0] - model.mu
    expected = math.sqrt(model.omega + model.alpha * e0 * e0 + model.beta * sigma[0] ** 2)
    assert sigma[1] == pytest.approx(expected)
    changed = returns[:2000] + [r * 4 for r in returns[2000:]]
    assert model.filter(changed)[:2001] == sigma[:2001]  # sigma[2000] uses data <= 1999
    assert model.filter(changed)[2002] != sigma[2002]
    abs_ret = [abs(r - model.mu) for r in returns[1:]]
    corr_pairs = list(zip(sigma[1:], abs_ret, strict=True))
    mean_s = sum(s for s, _ in corr_pairs) / len(corr_pairs)
    mean_a = sum(a for _, a in corr_pairs) / len(corr_pairs)
    cov = sum((s - mean_s) * (a - mean_a) for s, a in corr_pairs)
    var_s = sum((s - mean_s) ** 2 for s, _ in corr_pairs)
    var_a = sum((a - mean_a) ** 2 for _, a in corr_pairs)
    assert cov / math.sqrt(var_s * var_a) > 0.3


def test_forecast_mean_reverts_to_unconditional_volatility(returns, model):
    path = model.forecast(2000, last_returns=returns)
    assert path[0] == pytest.approx(model.sigma_path(returns)[-1])
    assert path[-1] == pytest.approx(model.unconditional_vol, rel=1e-3)
    # forecast variance decays geometrically toward the long-run level
    long_run = model.unconditional_vol**2
    gap = [p * p - long_run for p in path[:4]]
    assert gap[2] / gap[1] == pytest.approx(model.persistence, rel=1e-6)
    assert len(model.forecast(5, last_returns=[])) == 5


def test_fit_is_deterministic_and_warm_start_agrees(returns, model):
    assert fit_garch(returns) == model
    warm = fit_garch(returns, start=fit_garch(returns[:3000]))
    assert warm.loglik == pytest.approx(model.loglik, abs=0.05)


@pytest.mark.parametrize(
    "call",
    [
        lambda: fit_garch([0.01, -0.01] * 10),
        lambda: fit_garch([0.0] * 100),
        lambda: fit_garch([0.01] * 100),
        lambda: fit_garch([0.01, float("nan")] * 50),
        lambda: fit_garch([0.01, None] * 50),
        lambda: fit_garch(simulate_garch(100), dist="laplace"),
    ],
)
def test_fit_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()


def test_forecast_rejects_bad_horizon(model):
    with pytest.raises(ValueError):
        model.forecast(0, last_returns=[0.01])


# Reference log-likelihoods at fixed parameters.  Frozen from arch 9.0.0 (numpy 2.5.5):
#   ConstantMean(r, volatility=GARCH(p=1, o=0, q=1), distribution=Normal()/StudentsT())
#   .volatility.compute_variance(params, r - mu, sigma2, backcast, bounds) with backcast set to the
#   unconditional variance omega / (1 - alpha - beta), then distribution.loglikelihood(...).
# The data are simulate_garch(400, seed=11) and simulate_garch(400, seed=12, t_df=5).
ARCH_NORMAL = (
    (3e-4, 2e-6, 0.08, 0.90), 1262.0067672592647
)  # fmt: skip
ARCH_T5 = ((2e-4, 3e-6, 0.10, 0.85), 5.0, 1397.8022042566117)


def test_log_likelihood_matches_arch_at_fixed_parameters():
    (mu, omega, alpha, beta), want = ARCH_NORMAL
    r = simulate_garch(400, seed=11)
    got = GarchModel(mu, omega, alpha, beta, 0.0, 400).log_likelihood(r)
    assert got == pytest.approx(want, rel=1e-12)
    (mu, omega, alpha, beta), nu, want_t = ARCH_T5
    rt = simulate_garch(400, seed=12, t_df=5)
    heavy = GarchModel(mu, omega, alpha, beta, 0.0, 400, dist="t", nu=nu)
    assert heavy.log_likelihood(rt) == pytest.approx(want_t, rel=1e-12)


def test_fit_maximises_the_arch_verified_likelihood(returns, model):
    assert model.log_likelihood(returns) == pytest.approx(model.loglik, rel=1e-12)
    assert model.converged
    for dmu, k, da, db in ((1e-4, 1, 0, 0), (0, 1.2, 0, 0), (0, 1, 0.01, 0), (0, 1, 0, -0.01)):
        other = GarchModel(
            model.mu + dmu, model.omega * k, model.alpha + da, model.beta + db, 0.0, len(returns)
        )
        assert other.log_likelihood(returns) < model.loglik


def test_t_fit_is_consistent_with_its_own_likelihood():
    r = simulate_garch(1500, seed=4, t_df=5)
    fit = fit_garch(r, dist="t")
    assert fit.log_likelihood(r) == pytest.approx(fit.loglik, rel=1e-12)
    assert fit.converged and 3.0 < fit.nu < 12.0


def test_converged_flag_reports_an_exhausted_optimiser(monkeypatch, returns):
    from vietquant.numerics import optimize
    from vietquant.stats import volatility

    real = optimize.nelder_mead
    monkeypatch.setattr(
        volatility, "nelder_mead", lambda f, x0, **kw: real(f, x0, **{**kw, "max_iter": 5})
    )
    assert not fit_garch(returns).converged
