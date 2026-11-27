"""Slippage / impact zoo against closed forms (zipline, Almgren et al., Obizhaeva-Wang)."""

from __future__ import annotations

import math
import statistics
from decimal import Decimal

import pytest

from vietquant.backtest.execution import (
    AlmgrenChrissImpact,
    FixedSpreadSlippage,
    TransientImpact,
    VolumeShareSlippage,
    build_slippage,
)
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, Side

D = Decimal
FINE = Instrument("A", tick_size=D("0.0001"))
CENT = Instrument("A", tick_size=D("0.01"))


def wide(ref="100", v="10000", ts=1, symbol="A") -> Bar:
    r = D(ref)
    return Bar(symbol, ts, r, r * 2, r / 2, r, D(v))


# -- fixed spread ---------------------------------------------------------------------


def test_fixed_spread_pays_half_the_spread_against_the_order():
    b = wide("100")
    m = FixedSpreadSlippage(spread=D("0.10"))
    assert m.adjust(CENT, Side.BUY, D(1), D(100), b) == D("100.05")
    assert m.adjust(CENT, Side.SELL, D(1), D(100), b) == D("99.95")
    bps = FixedSpreadSlippage(spread_bps=D(20))  # half = 10 bps of 100
    assert bps.adjust(CENT, Side.BUY, D(1), D(100), b) == D("100.10")
    both = FixedSpreadSlippage(D("0.10"), D(20))
    assert both.adjust(CENT, Side.SELL, D(1), D(100), b) == D("99.85")
    # clamped to the bar
    narrow = Bar("A", 1, D(100), D(100), D(100), D(100), D(1))
    assert m.adjust(CENT, Side.BUY, D(1), D(100), narrow) == D(100)
    with pytest.raises(ValueError):
        FixedSpreadSlippage(spread=D(-1))


# -- volume share (zipline) -----------------------------------------------------------


def zipline_price(price, q, vol, volume_limit=0.025, price_impact=0.1, direction=1):
    """zipline.finance.slippage.VolumeShareSlippage._process_order on scalars."""
    volume_share = min(q / vol, volume_limit)
    return price + volume_share**2 * math.copysign(price_impact, direction) * price


@pytest.mark.parametrize(
    ("q", "vol"), [(200, 10_000), (100, 10_000), (1000, 10_000), (50, 1_000_000)]
)
def test_volume_share_equals_zipline_formula(q, vol):
    model = VolumeShareSlippage()
    b = wide("1000", str(vol))
    for side, direction in ((Side.BUY, 1), (Side.SELL, -1)):
        got = model.adjust(FINE, side, D(q), D(1000), b)
        want = zipline_price(1000.0, q, vol, direction=direction)
        assert abs(float(got) - want) <= 1e-4 + 1e-12  # one tick of snapping at most


def test_volume_share_scalar_example_and_cap():
    b = wide("1000", "10000")
    m = VolumeShareSlippage()
    assert m.adjust(CENT, Side.BUY, D(200), D(1000), b) == D("1000.04")  # share .02
    assert m.adjust(CENT, Side.BUY, D(5000), D(1000), b) == D("1000.07")  # capped at .025: .0625 up
    assert m.adjust(CENT, Side.BUY, D(1), D(1000), wide("1000", "0")) == D("1000.07")
    custom = VolumeShareSlippage(volume_limit=D("0.1"), price_impact=D("0.5"))
    assert custom.adjust(CENT, Side.SELL, D(1000), D(1000), b) == D("995")
    with pytest.raises(ValueError):
        VolumeShareSlippage(volume_limit=D(0))


# -- Almgren-Chriss -------------------------------------------------------------------


def ac_oracle(ref, x, vol, sigma, *, gamma, eta, alpha, beta, delta, shares_out, t, perm_frac):
    share = min(1.0, x / vol)
    temp = eta * sigma * (share / t) ** beta
    perm = gamma * sigma * share**alpha * ((shares_out / vol) ** delta if shares_out else 1.0)
    return ref * (1 + temp + perm_frac * perm)


def test_almgren_chriss_noise_free_matches_the_closed_form():
    sigma = 0.02
    params = {"gamma": 0.314, "eta": 0.142, "alpha": 1.0, "beta": 0.6, "delta": 0.25}
    b = wide("100", "10000")
    for x, shares_out, t in ((100, None, 1.0), (250, 5e6, 1.0), (250, 5e6, 0.5), (20000, 1e7, 2.0)):
        m = AlmgrenChrissImpact(
            gamma=D("0.314"),
            eta=D("0.142"),
            shares_out=None if shares_out is None else D(str(shares_out)),
            impact_time=D(str(t)),
            sigma=D("0.02"),
        )
        want = ac_oracle(
            100.0, x, 10000, sigma, **params, shares_out=shares_out, t=t, perm_frac=0.5
        )
        for side in Side:
            got = float(m.adjust(FINE, side, D(x), D(100), b))
            mirrored = 100.0 + side.sign * (want - 100.0)
            assert abs(got - mirrored) <= 1e-4 + 1e-9


def test_almgren_chriss_limits_and_parkinson_default():
    b = wide("100", "10000")
    zero = AlmgrenChrissImpact(gamma=D(0), eta=D(0))
    assert zero.adjust(CENT, Side.BUY, D(500), D(100), b) == D(100)
    # permanent only, linear in size: doubling the order doubles the impact
    perm = AlmgrenChrissImpact(eta=D(0), sigma=D("0.02"), permanent_fraction=D(1))
    one = perm.adjust(FINE, Side.BUY, D(100), D(100), b) - 100
    two = perm.adjust(FINE, Side.BUY, D(200), D(100), b) - 100
    assert abs(two - 2 * one) <= D("0.0002")
    # temporary only with beta=1 is linear too; no permanent_fraction effect
    temp = AlmgrenChrissImpact(gamma=D(0), beta=D(1), sigma=D("0.02"))
    assert temp.impact(D(100), b) * 2 == temp.impact(D(200), b)
    # default sigma is the bar's Parkinson volatility
    sigma = math.log(2.0 / 0.5) / (2 * math.sqrt(math.log(2)))  # H/L = 4
    auto = AlmgrenChrissImpact(gamma=D(0)).impact(D(100), b)
    assert abs(float(auto) - 0.142 * sigma * 0.01**0.6) < 1e-9
    with pytest.raises(ValueError):
        AlmgrenChrissImpact(permanent_fraction=D(2))
    with pytest.raises(ValueError):
        AlmgrenChrissImpact(impact_time=D(0))


def test_almgren_chriss_noise_is_seeded_unbiased_and_call_order_free():
    m = AlmgrenChrissImpact(gamma=D(0), eta=D(0), noise_bps=D(10), seed=5)
    other = AlmgrenChrissImpact(gamma=D(0), eta=D(0), noise_bps=D(10), seed=6)
    draws = []
    for ts in range(1, 3001):
        b = wide("100", "10000", ts=ts)
        draws.append(float(m.adjust(FINE, Side.BUY, D(1), D(100), b)) / 100 - 1)
    assert abs(statistics.fmean(draws)) < 4 * 0.001 / math.sqrt(3000)
    assert abs(statistics.pstdev(draws) - 0.001) < 0.0001
    b = wide("100", "10000", ts=17)
    assert m.adjust(FINE, Side.BUY, D(1), D(100), b) == m.adjust(FINE, Side.BUY, D(1), D(100), b)
    assert m.adjust(FINE, Side.BUY, D(1), D(100), b) != other.adjust(
        FINE, Side.BUY, D(1), D(100), b
    )


# -- transient (Obizhaeva-Wang) -------------------------------------------------------


def test_transient_first_fill_is_the_half_impact_of_a_block():
    m = TransientImpact(kappa=D("0.1"), resilience=D(1))
    b = wide("100", "10000")
    got = m.adjust(FINE, Side.BUY, D(100), D(100), b)  # share .01
    assert got == D("100.0500")  # 100 * (1 + 0.1 * 0.01 / 2)


def test_transient_displacement_decays_exponentially_between_bars():
    rho = D(math.log(2))  # half-life one day
    m = TransientImpact(kappa=D("0.1"), resilience=rho)
    m.adjust(FINE, Side.BUY, D(100), D(100), wide("100", "10000", ts=NS_PER_DAY))
    assert abs(m.displacement("A", NS_PER_DAY) - D("0.001")) == 0
    assert abs(m.displacement("A", 2 * NS_PER_DAY) - D("0.0005")) < D("1e-15")
    assert abs(m.displacement("A", 4 * NS_PER_DAY) - D("0.001") / 8) < D("1e-15")
    got = m.adjust(FINE, Side.BUY, D(100), D(100), wide("100", "10000", ts=2 * NS_PER_DAY))
    # 100 * (1 + 0.0005 residual + 0.0005 block half-impact); exp() is inexact: one tick of slack
    assert abs(got - D("100.1000")) <= D("0.0001")
    # the displacement now holds the residual plus the new full impact
    assert abs(m.displacement("A", 2 * NS_PER_DAY) - D("0.0015")) < D("1e-15")


def test_transient_decay_limits_permanent_and_temporary():
    perm = TransientImpact(kappa=D("0.1"), resilience=D(0))
    temp = TransientImpact(kappa=D("0.1"), resilience=D(10**6))
    for n in range(1, 6):
        b = wide("100", "10000", ts=n * NS_PER_DAY)
        perm.adjust(FINE, Side.BUY, D(100), D(100), b)
        assert perm.displacement("A", n * NS_PER_DAY) == D("0.001") * n  # accumulates
        got = temp.adjust(FINE, Side.BUY, D(100), D(100), b)
        assert got == D("100.0500")  # only this trade's half impact; nothing carried
    assert abs(temp.displacement("A", 6 * NS_PER_DAY)) < D("1e-300")
    third = perm.adjust(FINE, Side.BUY, D(100), D(100), wide("100", "10000", ts=6 * NS_PER_DAY))
    assert third == D("100.5500")  # 5 * 0.1% carried + 0.05%


def test_transient_sells_cheapen_later_buys_and_symbols_are_independent():
    m = TransientImpact(kappa=D("0.1"), resilience=D(0))
    m.adjust(FINE, Side.SELL, D(100), D(100), wide("100", "10000", ts=1))
    buy = m.adjust(FINE, Side.BUY, D(100), D(100), wide("100", "10000", ts=2))
    assert buy == D("99.9500")  # 100 * (1 - 0.001 + 0.0005)
    assert m.displacement("B", 5) == 0
    other = m.adjust(FINE, Side.BUY, D(100), D(100), wide("100", "10000", ts=2, symbol="B"))
    assert other == D("100.0500")


def test_transient_time_reversal_resets_and_reset_clears():
    m = TransientImpact(kappa=D("0.1"), resilience=D(0))
    m.adjust(FINE, Side.BUY, D(100), D(100), wide("100", "10000", ts=10))
    assert m.displacement("A", 5) == 0  # a new run started: state dropped
    m.adjust(FINE, Side.BUY, D(100), D(100), wide("100", "10000", ts=11))
    m.reset()
    assert m.displacement("A", 11) == 0
    for bad in ({"kappa": D(-1)}, {"resilience": D(-1)}, {"unit_ns": 0}):
        with pytest.raises(ValueError):
            TransientImpact(**bad)


# -- construction from config ---------------------------------------------------------


def test_build_slippage_names_and_errors():
    assert build_slippage("fixed_spread", {"spread": "0.2"}) == FixedSpreadSlippage(D("0.2"))
    assert build_slippage("volume_share", {"volume_limit": "0.1"}).volume_limit == D("0.1")
    ac = build_slippage("almgren_chriss", {"eta": "0.2", "shares_out": 1000000, "seed": 3})
    assert ac.eta == D("0.2") and ac.shares_out == D(1_000_000) and ac.seed == 3
    assert isinstance(
        build_slippage("transient", {"kappa": "0.2", "resilience": 2}), TransientImpact
    )
    assert build_slippage("sqrt_impact", {}).coefficient == D("0.1")
    with pytest.raises(ValueError, match="unknown slippage"):
        build_slippage("magic", {})
    with pytest.raises(ValueError, match="unknown keys"):
        build_slippage("fixed_spread", {"half": 1})
    with pytest.raises(ValueError):
        build_slippage("fixed_bps", {"bps": True})
