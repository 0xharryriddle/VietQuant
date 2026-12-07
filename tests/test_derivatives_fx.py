"""FX options: Garman-Kohlhagen, delta conventions, smile quotes, quantos and symmetry."""

import math
import random

import pytest

from vietquant.derivatives.forwards import forward_price
from vietquant.derivatives.fx import (
    FDSymmetry,
    FXSmile,
    foreign_domestic_symmetry,
    fx_atm_strike,
    fx_delta,
    fx_forward,
    fx_forward_points,
    fx_smile,
    fx_smile_vol,
    fx_strike_from_delta,
    garman_kohlhagen,
    quanto_forward,
    quanto_option,
)
from vietquant.derivatives.montecarlo import GBMModel, MCConfig, mc_price
from vietquant.derivatives.pricing import bs_price

S, T, RD, RF, SIG = 1.2, 0.75, 0.03, 0.01, 0.12
CONVENTIONS = ("spot", "forward", "spot_pa", "forward_pa")
STRIKES = (1.05, 1.2, 1.3)


# ------------------------------------------------------------------------------------ prices
def test_garman_kohlhagen_is_black_scholes_with_foreign_rate_as_yield():
    for k in STRIKES:
        for kind in ("call", "put"):
            assert garman_kohlhagen(S, k, T, RD, RF, SIG, kind) == bs_price(
                S, k, T, RD, SIG, RF, kind
            )
    # QuantLib 1.44 AnalyticEuropeanEngine with the foreign rate as dividend curve (flat curves,
    # Actual/360, 180 days): S=1.56, K=1.60, T=0.5, rd=0.06, rf=0.08, sigma=0.12
    assert garman_kohlhagen(1.56, 1.60, 0.5, 0.06, 0.08, 0.12) == pytest.approx(
        0.02909925314943963, abs=1e-14
    )
    assert garman_kohlhagen(1.56, 1.60, 0.5, 0.06, 0.08, 0.12, "put") == pytest.approx(
        0.0829805817494286, abs=1e-14
    )
    # documented limit at expiry: intrinsic value
    assert garman_kohlhagen(1.3, 1.2, 0.0, RD, RF, SIG) == pytest.approx(0.1, abs=1e-15)


def test_put_call_parity():
    # C - P = S e^(-rf t) - K e^(-rd t) = e^(-rd t) (F - K)
    fwd = fx_forward(S, T, RD, RF)
    for k in STRIKES:
        diff = garman_kohlhagen(S, k, T, RD, RF, SIG) - garman_kohlhagen(
            S, k, T, RD, RF, SIG, "put"
        )
        assert diff == pytest.approx(math.exp(-RD * T) * (fwd - k), abs=1e-14)


def test_forward_and_points():
    # covered interest parity is the cost-of-carry forward with the foreign rate as the yield
    assert fx_forward(S, T, RD, RF) == pytest.approx(forward_price(S, T, RD, RF), abs=1e-15)
    # hand calculation: spot 0.6200, 2 years, domestic 7%, foreign 5%:
    # 0.62 e^(0.02 * 2) = 0.62 * 1.0408108 = 0.6453027, i.e. 253.03 points of 0.0001
    assert fx_forward(0.62, 2.0, 0.07, 0.05) == pytest.approx(0.6453027, abs=5e-8)
    assert fx_forward_points(0.62, 2.0, 0.07, 0.05) == pytest.approx(253.03, abs=5e-3)
    # simple rates: borrow 1 foreign, convert, deposit domestic -> S (1 + rd t) / (1 + rf t)
    assert fx_forward(25_000.0, 0.5, 0.045, 0.04, compounding="simple") == pytest.approx(
        25_000.0 * 1.0225 / 1.02, abs=1e-9
    )
    assert fx_forward_points(25_000.0, 0.5, 0.045, 0.04, compounding="simple", pip=1.0) == (
        pytest.approx(25_000.0 * 1.0225 / 1.02 - 25_000.0, abs=1e-9)
    )
    assert fx_forward(S, 0.0, RD, RF) == S
    # equal rates: no points
    assert fx_forward_points(S, T, 0.02, 0.02) == pytest.approx(0.0, abs=1e-9)


# ------------------------------------------------------------------------------------ deltas
def test_deltas_match_finite_differences_and_premium_adjustment():
    h = 1e-5
    for k in STRIKES:
        for kind in ("call", "put"):
            price = garman_kohlhagen(S, k, T, RD, RF, SIG, kind)
            bumped = garman_kohlhagen(S + h, k, T, RD, RF, SIG, kind) - garman_kohlhagen(
                S - h, k, T, RD, RF, SIG, kind
            )
            spot = fx_delta(S, k, T, RD, RF, SIG, kind)
            # spot delta is dV/dS (central difference, error O(h^2))
            assert spot == pytest.approx(bumped / (2 * h), abs=1e-8)
            # forward delta is the spot delta without the foreign discount factor
            fwd = fx_delta(S, k, T, RD, RF, SIG, kind, convention="forward")
            assert fwd == pytest.approx(spot * math.exp(RF * T), abs=1e-14)
            # premium-adjusted: subtract the premium in foreign currency (per unit of notional)
            assert fx_delta(S, k, T, RD, RF, SIG, kind, convention="spot_pa") == pytest.approx(
                spot - price / S, abs=1e-14
            )
            assert fx_delta(S, k, T, RD, RF, SIG, kind, convention="forward_pa") == pytest.approx(
                fwd - price * math.exp(RD * T) / fx_forward(S, T, RD, RF), abs=1e-14
            )


@pytest.mark.parametrize("convention", CONVENTIONS)
def test_delta_strike_round_trip(convention):
    for sigma, t in ((0.12, 0.75), (0.05, 1 / 52), (0.35, 2.0)):
        for kind, delta in (("call", 0.25), ("call", 0.10), ("put", -0.25), ("put", -0.45)):
            k = fx_strike_from_delta(delta, S, t, RD, RF, sigma, kind, convention=convention)
            back = fx_delta(S, k, t, RD, RF, sigma, kind, convention=convention)
            assert back == pytest.approx(delta, abs=1e-10)
        # strike -> delta -> strike on the side of the smile used by the market
        for kind, k in (("call", 1.3), ("put", 1.1)):
            delta = fx_delta(S, k, t, RD, RF, sigma, kind, convention=convention)
            if abs(delta) > 1e-12:
                assert fx_strike_from_delta(
                    delta, S, t, RD, RF, sigma, kind, convention=convention
                ) == pytest.approx(k, rel=1e-9)


def test_premium_adjusted_call_delta_has_a_maximum():
    # (K/F) N(d2) rises and then falls in K; the root returned is on the falling side, so the
    # strike of a larger delta is lower, and a delta above the maximum has no strike
    k25 = fx_strike_from_delta(0.25, S, T, RD, RF, SIG, convention="forward_pa")
    k40 = fx_strike_from_delta(0.40, S, T, RD, RF, SIG, convention="forward_pa")
    assert k40 < k25 < fx_strike_from_delta(0.25, S, T, RD, RF, SIG, convention="forward")
    just_below = fx_delta(S, k40 * 0.999, T, RD, RF, SIG, convention="forward_pa")
    assert just_below > 0.40
    with pytest.raises(ValueError, match="above the largest premium-adjusted call delta"):
        fx_strike_from_delta(0.99, S, T, RD, RF, SIG, convention="forward_pa")
    # a premium-adjusted put delta can exceed 1 in size
    k = fx_strike_from_delta(-1.2, S, T, RD, RF, SIG, "put", convention="forward_pa")
    assert fx_delta(S, k, T, RD, RF, SIG, "put", convention="forward_pa") == pytest.approx(
        -1.2, abs=1e-10
    )


def test_atm_conventions():
    fwd = fx_forward(S, T, RD, RF)
    assert fx_atm_strike(S, T, RD, RF, SIG, convention="forward") == fwd
    assert fx_atm_strike(S, T, RD, RF, SIG, convention="spot") == S
    # delta-neutral straddle: call delta + put delta = 0 in the matching convention
    k = fx_atm_strike(S, T, RD, RF, SIG, convention="dns")
    assert k == pytest.approx(fwd * math.exp(0.5 * SIG * SIG * T), abs=1e-15)
    for convention in ("spot", "forward"):
        total = fx_delta(S, k, T, RD, RF, SIG, "call", convention=convention) + fx_delta(
            S, k, T, RD, RF, SIG, "put", convention=convention
        )
        assert total == pytest.approx(0.0, abs=1e-14)
    k_pa = fx_atm_strike(S, T, RD, RF, SIG, convention="dns_pa")
    for convention in ("spot_pa", "forward_pa"):
        total = fx_delta(S, k_pa, T, RD, RF, SIG, "call", convention=convention) + fx_delta(
            S, k_pa, T, RD, RF, SIG, "put", convention=convention
        )
        assert total == pytest.approx(0.0, abs=1e-14)
    assert k_pa < fwd < k
    # the forward delta of the delta-neutral call is exactly one half
    assert fx_delta(S, k, T, RD, RF, SIG, convention="forward") == pytest.approx(0.5, abs=1e-14)


# ------------------------------------------------------------------------------------- smile
@pytest.mark.parametrize("convention", CONVENTIONS)
def test_smile_pillars(convention):
    atm, rr, bf = 0.10, -0.015, 0.004
    atm_convention = "dns_pa" if convention.endswith("_pa") else "dns"
    smile = fx_smile(
        S, T, RD, RF, atm, rr, bf, delta_convention=convention, atm_convention=atm_convention
    )
    assert isinstance(smile, FXSmile)
    # the broker quotes are recovered from the wing vols by definition
    assert smile.vol_call - smile.vol_put == pytest.approx(rr, abs=1e-15)
    assert 0.5 * (smile.vol_call + smile.vol_put) - smile.vol_atm == pytest.approx(bf, abs=1e-15)
    assert smile.k_put < smile.k_atm < smile.k_call
    # each wing strike has the quoted delta at its own vol
    assert fx_delta(
        S, smile.k_call, T, RD, RF, smile.vol_call, "call", convention=convention
    ) == pytest.approx(0.25, abs=1e-10)
    assert fx_delta(
        S, smile.k_put, T, RD, RF, smile.vol_put, "put", convention=convention
    ) == pytest.approx(-0.25, abs=1e-10)
    assert smile.k_atm == fx_atm_strike(S, T, RD, RF, atm, convention=atm_convention)
    # the interpolation passes through the three pillars
    for k, vol in (
        (smile.k_put, smile.vol_put),
        (smile.k_atm, smile.vol_atm),
        (smile.k_call, smile.vol_call),
    ):
        assert fx_smile_vol(smile, k) == pytest.approx(vol, abs=1e-12)


def test_smile_interpolation_is_the_parabola_in_forward_delta():
    # Hand calculation: the parabola through (0.25, atm + bf + rr/2), (0.5, atm) and
    # (0.75, atm + bf - rr/2) is vol(D) = atm - 2 rr (D - 0.5) + 16 bf (D - 0.5)^2, with D the
    # forward call delta.  For forward deltas and the delta-neutral ATM the pillars sit at
    # D = 0.75, 0.5, 0.25.
    atm, rr, bf = 0.10, -0.015, 0.004
    smile = fx_smile(S, T, RD, RF, atm, rr, bf, delta_convention="forward")
    for k in (1.16, 1.19, 1.2227, 1.25, 1.28):
        vol = fx_smile_vol(smile, k)
        d = fx_delta(S, k, T, RD, RF, vol, convention="forward")
        assert vol == pytest.approx(atm - 2 * rr * (d - 0.5) + 16 * bf * (d - 0.5) ** 2, abs=1e-12)
    # a negative risk reversal makes low strikes more expensive; a positive butterfly lifts both
    assert fx_smile_vol(smile, 1.16) > fx_smile_vol(smile, 1.28) > 0.0
    # flat quotes give a flat smile
    flat = fx_smile(S, T, RD, RF, atm, 0.0, 0.0)
    assert fx_smile_vol(flat, 1.25) == pytest.approx(atm, abs=1e-14)
    # outside the pillars: refused unless asked for, and then the same parabola in delta
    with pytest.raises(ValueError, match="strike must lie between"):
        fx_smile_vol(smile, 1.5)
    far = fx_smile_vol(smile, 1.5, extrapolate=True)
    d = fx_delta(S, 1.5, T, RD, RF, far, convention="forward")
    assert far == pytest.approx(atm - 2 * rr * (d - 0.5) + 16 * bf * (d - 0.5) ** 2, abs=1e-12)


def test_smile_vol_returns_every_pillar_on_random_smiles():
    # Regression: the root bracket was built from rounded parabola values, so a pillar at the
    # edge of the range (the ATM vol of a symmetric smile is the minimum of the parabola) could
    # fall outside it by one ulp and the solver raised.  Identity: the interpolation passes
    # through its own pillars.  The first case is the reported one.
    smile = fx_smile(1.2, 1 / 52, 0.03, 0.01, 0.05, 0.0, 0.002, delta_convention="forward")
    assert fx_smile_vol(smile, smile.k_atm) == pytest.approx(0.05, abs=1e-14)
    rng = random.Random(1)
    checked = 0
    for i in range(1500):
        spot = rng.uniform(0.5, 2.0)
        t = rng.choice([1 / 52, 1 / 12, 0.25, 0.5, 1.0, 2.0])
        rd, rf = rng.uniform(-0.01, 0.08), rng.uniform(-0.01, 0.08)
        atm, bf = rng.uniform(0.03, 0.4), rng.uniform(0.0, 0.02)
        rr = 0.0 if i % 2 == 0 else rng.uniform(-0.03, 0.03)  # half symmetric, half skewed
        smile = fx_smile(
            spot,
            t,
            rd,
            rf,
            atm,
            rr,
            bf,
            delta_convention=rng.choice(CONVENTIONS),
            atm_convention=rng.choice(["dns", "dns_pa", "forward"]),
        )
        for k, vol in (
            (smile.k_put, smile.vol_put),
            (smile.k_atm, smile.vol_atm),
            (smile.k_call, smile.vol_call),
        ):
            assert fx_smile_vol(smile, k) == pytest.approx(vol, abs=1e-12)
            checked += 1
    assert checked == 4500


# ------------------------------------------------------------------------------------ quanto
def test_quanto_matches_quantlib_and_limits():
    # QuantLib 1.44 QuantoEuropeanEngine (process discounted at the domestic rate 0.08, foreign
    # curve 0.05, dividend yield 0.04, sigma 0.2, FX vol 0.1): S=100, K=105, T=0.5, per unit of
    # fixed rate.  Both signs of the correlation, so the sign convention is pinned down.
    for rho, kind, value in (
        (0.3, "call", 3.552022612811185),
        (0.3, "put", 8.163619634685137),
        (-0.3, "call", 3.787009291189272),
        (-0.3, "put", 7.819242194263432),
    ):
        got = quanto_option(100, 105, 0.5, 0.08, 0.05, 0.2, 0.1, rho, 0.04, kind)
        assert got == pytest.approx(value, abs=1e-12)
    # the fixed rate scales the price
    price = quanto_option(100, 105, 0.5, 0.08, 0.05, 0.2, 0.1, 0.3, 0.04, fixed_rate=1.5)
    assert price == pytest.approx(1.5 * 3.552022612811185, abs=1e-12)
    # no correlation (or a fixed exchange rate): Black-Scholes at the foreign carry, discounted
    # at the domestic rate, i.e. bs_price with r = rd and q = rd - (rf - q)
    for kw in ({"sigma_fx": 0.1, "rho": 0.0}, {"sigma_fx": 0.0, "rho": 0.7}):
        for kind in ("call", "put"):
            got = quanto_option(100, 105, 0.5, 0.08, 0.05, 0.2, q=0.04, kind=kind, **kw)
            assert got == pytest.approx(
                bs_price(100, 105, 0.5, 0.08, 0.2, 0.08 - 0.05 + 0.04, kind), abs=1e-12
            )
    # forward and parity: C - P = Ep e^(-rd t) (F_q - K)
    fwd = quanto_forward(100, 0.5, 0.05, 0.2, 0.1, 0.3, 0.04)
    assert fwd == pytest.approx(100 * math.exp((0.05 - 0.04 - 0.3 * 0.2 * 0.1) * 0.5), abs=1e-12)
    put = quanto_option(100, 105, 0.5, 0.08, 0.05, 0.2, 0.1, 0.3, 0.04, "put", fixed_rate=1.5)
    assert price - put == pytest.approx(1.5 * math.exp(-0.04) * (fwd - 105), abs=1e-12)


def test_quanto_matches_monte_carlo_under_the_foreign_measure():
    # Independent route: price the same cash flow as a foreign investor.  The domestic payoff
    # Ep max(S_T - K, 0) is worth Ep max(S_T - K, 0) X_T in foreign currency, X = 1/E being the
    # foreign price of one domestic unit: an asset with yield rd, volatility sigma_E and
    # correlation -rho with S.  No quanto drift is put in by hand.  Domestic price = E_0 times
    # the foreign price.  100,000 antithetic paths; tolerance 3 standard errors (about 0.085).
    e0, rho = 1.5, 0.3
    model = GBMModel((100.0, 1.0 / e0), 0.05, (0.2, 0.1), (0.04, 0.08), ((1.0, -rho), (-rho, 1.0)))
    mc = mc_price(
        model,
        0.5,
        1,
        lambda path: 1.5 * max(path[0][-1] - 105.0, 0.0) * path[1][-1],
        (),
        MCConfig(n_paths=100_000, seed=2, antithetic=True),
    )
    closed = quanto_option(100, 105, 0.5, 0.08, 0.05, 0.2, 0.1, rho, 0.04, fixed_rate=1.5)
    assert abs(e0 * mc.price - closed) < 3 * e0 * mc.stderr


# ---------------------------------------------------------------------------------- symmetry
def test_foreign_domestic_symmetry():
    for k in STRIKES:
        for kind in ("call", "put"):
            sym = foreign_domestic_symmetry(S, k, T, RD, RF, SIG, kind)
            assert isinstance(sym, FDSymmetry)
            assert sym.domestic_view == garman_kohlhagen(S, k, T, RD, RF, SIG, kind)
            assert sym.residual == pytest.approx(0.0, abs=1e-15)
            assert sym.residual == sym.domestic_view - sym.foreign_view
    # a quote in VND per USD has the same symmetry at a very different scale
    sym = foreign_domestic_symmetry(25_000.0, 25_500.0, 0.5, 0.045, 0.04, 0.05)
    assert sym.foreign_view == pytest.approx(sym.domestic_view, rel=1e-12)


# -------------------------------------------------------------------------------- validation
def test_validation_errors():
    with pytest.raises(ValueError, match="spot must be positive"):
        garman_kohlhagen(0.0, 1.2, T, RD, RF, SIG)
    with pytest.raises(ValueError, match="sigma must be non-negative"):
        garman_kohlhagen(S, 1.2, T, RD, RF, -0.1)
    with pytest.raises(ValueError, match="rd must be a finite number"):
        fx_forward(S, T, math.inf, RF)
    with pytest.raises(ValueError, match="compounding must be"):
        fx_forward(S, T, RD, RF, compounding="annual")
    with pytest.raises(ValueError, match="pip must be positive"):
        fx_forward_points(S, T, RD, RF, pip=0.0)
    with pytest.raises(ValueError, match="convention must be"):
        fx_delta(S, 1.2, T, RD, RF, SIG, convention="pips")
    with pytest.raises(ValueError, match="kind must be"):
        fx_delta(S, 1.2, T, RD, RF, SIG, "both")
    with pytest.raises(ValueError, match="delta must be positive for a call"):
        fx_strike_from_delta(-0.25, S, T, RD, RF, SIG, "call")
    with pytest.raises(ValueError, match="delta is outside the range"):
        fx_strike_from_delta(0.999, S, T, RD, 0.05, SIG, "call", convention="spot")
    with pytest.raises(ValueError, match="convention must be"):
        fx_atm_strike(S, T, RD, RF, SIG, convention="money")
    with pytest.raises(ValueError, match="delta must lie in"):
        fx_smile(S, T, RD, RF, 0.1, 0.0, 0.0, delta=0.5)
    with pytest.raises(ValueError, match="both wing volatilities positive"):
        fx_smile(S, T, RD, RF, 0.1, 0.3, 0.0)
    with pytest.raises(ValueError, match="rho must lie in"):
        quanto_forward(100, 1.0, 0.05, 0.2, 0.1, 1.2)
    with pytest.raises(ValueError, match="fixed_rate must be positive"):
        quanto_option(100, 100, 1.0, 0.05, 0.03, 0.2, 0.1, 0.3, fixed_rate=0.0)
    with pytest.raises(ValueError, match="strike must be positive"):
        foreign_domestic_symmetry(S, -1.0, T, RD, RF, SIG)
