"""The market-making kit's models: online ridge, embargoed target, quote models and their slot,
adverse-selection book, guards, intensity and the signal feed.  The engines that call them are
tested in ``test_regime_maker.py``."""

from __future__ import annotations

import math
import random

import pytest

from vietquant import layers
from vietquant.hft.kit import SignalFeed
from vietquant.optimal.adverse import AdverseSelectionBook
from vietquant.optimal.alpha_model import AlphaModel, EmbargoedTarget, OnlineRidge
from vietquant.optimal.market_making import glft_asymptotic
from vietquant.optimal.mm_guards import FlickerGuard, LeadGuard, PendingFence
from vietquant.optimal.mm_kit import MakerKit
from vietquant.optimal.online_intensity import OnlineIntensity
from vietquant.optimal.quote_models import (
    AvellanedaStoikovQuotes,
    Depths,
    FixedQuotes,
    GLFTQuotes,
    QuoteState,
    make_quote_model,
    quote_models,
)
from vietquant.plugins import PluginError

SEC = 1_000_000_000


def state(**kw) -> QuoteState:
    base = dict(
        fair=50_000.0,
        sigma_bps=2.0,
        inventory=0.0,
        max_inventory=5.0,
        maker_fee_bps=0.0,
        alpha_bps=0.0,
        tick=1.0,
        size=1.0,
    )
    return QuoteState(**{**base, **kw})


# -- OnlineRidge ----------------------------------------------------------------------------


def _stream(rng: random.Random, n: int, weights, noise=0.2):
    for _ in range(n):
        z = [rng.gauss(0, 1) for _ in weights]
        x = [5.0 + 2.0 * z[0], -1.0 + 0.5 * z[1]][: len(weights)]  # unequal means and scales
        yield x, sum(w * v for w, v in zip(weights, z, strict=True)) + rng.gauss(0, noise)


def test_ridge_recovers_known_coefficients_on_unstandardised_features():
    model = OnlineRidge(2, forgetting=1.0, ridge=1.0, min_obs=10)
    for x, y in _stream(random.Random(1), 4000, (1.5, -0.8)):
        model.update(x, y)
    w = model.coefficients
    assert w[0] == pytest.approx(1.5, abs=0.05) and w[1] == pytest.approx(-0.8, abs=0.05)
    x = [5.0 + 2.0 * 1.0, -1.0 + 0.5 * -1.0]  # z = (1, -1): 1.5 + 0.8
    assert model.predict(x) == pytest.approx(2.3, abs=0.12)


def test_forgetting_follows_a_change_of_regime_and_no_forgetting_does_not():
    def fit(forgetting: float) -> float:
        model = OnlineRidge(2, forgetting=forgetting, ridge=1.0, min_obs=10)
        rng = random.Random(2)
        for x, y in _stream(rng, 3000, (1.0, 0.0)):
            model.update(x, y)
        for x, y in _stream(rng, 3000, (-1.0, 0.0)):
            model.update(x, y)
        return model.coefficients[0]

    assert fit(0.99) == pytest.approx(-1.0, abs=0.3)
    assert abs(fit(1.0)) < 0.2  # the two halves cancel


def test_ridge_caps_and_waits_for_min_obs():
    model = OnlineRidge(1, forgetting=1.0, ridge=0.1, coef_cap=0.5, pred_cap=1.0, min_obs=50)
    rng = random.Random(3)
    for k in range(60):
        v = rng.gauss(0, 1)
        if k == 10:
            assert model.predict([3.0]) == 0.0  # fewer than min_obs updates
        model.update([v], 5.0 * v)
    assert model.coefficients[0] == pytest.approx(0.5)  # capped
    assert model.predict([100.0]) == 1.0 and model.predict([-100.0]) == -1.0


def test_ridge_rejects_bad_settings():
    for kwargs in ({"forgetting": 0.0}, {"forgetting": 1.5}, {"ridge": 0.0}, {"min_obs": 0}):
        with pytest.raises(ValueError):
            OnlineRidge(2, **kwargs)
    with pytest.raises(ValueError):
        OnlineRidge(0)
    with pytest.raises(ValueError):
        OnlineRidge(2).predict([1.0])


# -- embargo ---------------------------------------------------------------------------------


def test_a_sample_is_released_only_after_the_horizon_with_its_forward_return():
    target = EmbargoedTarget(2 * SEC)
    target.push(0, [1.0], 100.0)
    target.push(1 * SEC, [2.0], 100.0)
    assert target.mature(2 * SEC - 1, 101.0) == []
    out = target.mature(2 * SEC, 101.0)
    assert out == [((1.0,), pytest.approx(100.0))]  # 1 % = 100 bps
    assert target.mature(2 * SEC, 101.0) == []  # released once
    assert len(target) == 1


def test_alpha_never_trains_on_a_label_inside_the_horizon():
    model = AlphaModel(1, horizon_s=1.0, warmup_s=0.0, min_obs=1)
    mids = [100.0 * (1 + 1e-4 * i) for i in range(30)]
    for i, mid in enumerate(mids):
        model.update(i * SEC // 10, [float(i % 3)], mid)  # 10 samples per horizon
        # a sample at step i is released at step i + 10 at the earliest
        assert model.trained == max(0, i - 9)


def test_alpha_learns_a_planted_relationship_and_is_zero_during_warmup():
    rng = random.Random(4)
    model = AlphaModel(
        1, horizon_s=0.5, forgetting=0.9999, ridge=1.0, cap_bps=50.0, warmup_s=5.0, min_obs=20
    )
    mid, feature, trail = 100.0, 0.0, []
    for step in range(4000):
        now = step * SEC // 10
        alpha = model.update(now, [feature], mid)
        if now < 5 * SEC:
            assert alpha == 0.0
        trail.append((alpha, feature))
        # the next 0.5 s of return is 2 bps per unit of the feature just shown, plus noise
        mid *= 1 + (2e-4 * feature + rng.gauss(0, 2e-4)) / 5.0
        feature = rng.gauss(0, 1)
    late = trail[2000:]
    corr = sum(a * f for a, f in late) / math.sqrt(
        sum(a * a for a, _ in late) * sum(f * f for _, f in late)
    )
    assert corr > 0.8


def test_alpha_skips_a_non_finite_feature():
    model = AlphaModel(2, warmup_s=0.0, min_obs=1)
    assert model.update(0, [1.0, math.nan], 100.0) == 0.0
    assert len(model._target) == 0


# -- quote models ----------------------------------------------------------------------------


@pytest.mark.parametrize("inventory", [-5.0, -2.5, 0.0, 1.0, 4.0, 5.0])
@pytest.mark.parametrize("half,skew,vol_k,vol", [(2.0, 2.0, 0.0, 0.0), (3.5, 3.5, 1.0, 6.0)])
def test_fixed_reproduces_the_old_quotes_exactly(inventory, half, skew, vol_k, vol):
    model = FixedQuotes(half_spread_bps=half, skew_bps=skew, vol_k=vol_k)
    s = state(inventory=inventory, vol_bps=vol)
    depths = model.depths(s)
    h = max(half, vol_k * vol) * 1e-4 if vol_k > 0 else half * 1e-4
    fair_skewed = s.fair * (1 - skew * 1e-4 * inventory / s.max_inventory)
    assert s.fair * (1 - depths.bid * 1e-4) == pytest.approx(fair_skewed * (1 - h), rel=1e-12)
    assert s.fair * (1 + depths.ask * 1e-4) == pytest.approx(fair_skewed * (1 + h), rel=1e-12)


def test_fixed_skew_defaults_to_the_half_spread():
    a = FixedQuotes(half_spread_bps=3.0).depths(state(inventory=2.0))
    b = FixedQuotes(half_spread_bps=3.0, skew_bps=3.0).depths(state(inventory=2.0))
    assert a == b


def test_glft_depths_match_glft_asymptotic_after_unit_conversion():
    fair, a, k_bps, gamma_bps, sigma_bps, q = 50_000.0, 0.05, 0.7, 0.05, 2.0, 2.0
    model = GLFTQuotes(gamma=gamma_bps, a=a, k_bps=k_bps)
    got = model.depths(state(fair=fair, sigma_bps=sigma_bps, inventory=q, size=1.0))
    unit = fair * 1e-4  # one bp in price
    ref = glft_asymptotic(
        a=a, k=k_bps / unit, gamma=gamma_bps / unit, sigma=sigma_bps * unit, delta=1.0
    )
    bid_price, ask_price = ref.depths(q)
    assert got.bid == pytest.approx(bid_price / unit, rel=1e-12)
    assert got.ask == pytest.approx(ask_price / unit, rel=1e-12)
    # scale free: the same bps depths at another price level
    other = model.depths(state(fair=80.0, sigma_bps=sigma_bps, inventory=q, size=1.0))
    assert other.bid == pytest.approx(got.bid, rel=1e-12)
    # inventory in order sizes: 4 units of size 2 is q = 2
    sized = model.depths(state(fair=fair, sigma_bps=sigma_bps, inventory=4.0, size=2.0))
    assert sized.bid == pytest.approx(got.bid, rel=1e-12)


def test_glft_skews_against_inventory_and_uses_the_online_fit():
    model = GLFTQuotes(gamma=0.05, a=0.05, k_bps=0.7)
    long = model.depths(state(inventory=3.0))
    short = model.depths(state(inventory=-3.0))
    assert long.bid > long.ask and short.ask > short.bid  # a long maker quotes its bid away
    base = model.depths(state())
    fitted = model.depths(state(intensity=(0.5, 2.0)))
    assert fitted != base  # k and A of the fit replace the priors
    flat_fit = model.depths(state(intensity=(0.05, 0.7)))
    assert flat_fit == base


def test_avellaneda_stoikov_reservation_and_spread():
    gamma, k, tau, sigma = 0.05, 0.7, 10.0, 2.0
    model = AvellanedaStoikovQuotes(gamma=gamma, k_bps=k, horizon_s=tau)
    d = model.depths(state(sigma_bps=sigma, inventory=2.0))
    shift = 2.0 * gamma * sigma**2 * tau
    half = 0.5 * gamma * sigma**2 * tau + math.log(1 + gamma / k) / gamma
    assert d.bid == pytest.approx(shift + half) and d.ask == pytest.approx(half - shift)
    assert d.bid + d.ask == pytest.approx(
        gamma * sigma**2 * tau + 2 / gamma * math.log(1 + gamma / k)
    )


@pytest.mark.parametrize("make", [
    lambda **kw: FixedQuotes(half_spread_bps=0.5, **kw),
    lambda **kw: GLFTQuotes(gamma=1e-3, a=5.0, k_bps=5.0, **kw),
    lambda **kw: AvellanedaStoikovQuotes(gamma=1e-3, k_bps=5.0, horizon_s=0.1, **kw),
])  # fmt: skip
def test_every_model_keeps_the_fee_floor_and_adds_the_premium(make):
    model = make(min_margin_bps=0.2)
    s = state(maker_fee_bps=1.5, sigma_bps=0.1)
    d = model.depths(s)
    assert d.bid >= 1.7 - 1e-9 and d.ask >= 1.7 - 1e-9  # flat inventory: depth = half spread
    inv = model.depths(state(maker_fee_bps=1.5, sigma_bps=0.1, inventory=2.0))
    # with inventory the floor holds around the reservation price: the sum of both depths
    assert inv.bid + inv.ask >= 2 * 1.7 - 1e-3  # (the fixed model's skew is multiplicative)
    wide = model.depths(state(maker_fee_bps=1.5, sigma_bps=0.1, premium_bid_bps=3.0))
    assert wide.bid > d.bid + 1.0 and wide.ask == pytest.approx(d.ask)  # past the floor
    small = model.depths(state(maker_fee_bps=1.5, sigma_bps=0.1, premium_bid_bps=0.1))
    assert small.bid == pytest.approx(d.bid)  # inside the floor: the floor binds
    rebate = model.depths(state(maker_fee_bps=-0.3, sigma_bps=0.1))
    assert min(rebate.bid, rebate.ask) >= 0.0


def test_a_side_is_switched_off_by_the_alpha_gate_and_by_a_large_premium():
    model = FixedQuotes(half_spread_bps=2.0, alpha_gate_bps=1.0, max_premium_bps=3.0)
    assert model.depths(state(alpha_bps=0.5)) == model.depths(state())
    assert model.depths(state(alpha_bps=-1.5)).bid is None  # price falling: no bid
    assert model.depths(state(alpha_bps=-1.5)).ask is not None
    assert model.depths(state(alpha_bps=1.5)).ask is None
    assert model.depths(state(premium_ask_bps=3.5)) == Depths(model.depths(state()).bid, None)


def test_quote_model_options_are_validated_and_tunable():
    with pytest.raises(ValueError):
        FixedQuotes(half_spread_bps=0.0)
    with pytest.raises(ValueError):
        GLFTQuotes(gamma=-1.0)
    with pytest.raises(ValueError):
        FixedQuotes(min_margin_bps=-0.1)
    model = GLFTQuotes()
    model.set_param("gamma", 0.2)
    assert model.gamma == 0.2
    with pytest.raises(ValueError, match="not a parameter"):
        model.set_param("half_spread_bps", 2.0)


# -- the slot ---------------------------------------------------------------------------------


def test_quote_models_are_a_slot_of_the_models_layer():
    assert layers.SLOTS["quote_models"][0] == "models"
    registry = layers.slot("quote_models")
    assert registry is quote_models
    assert registry.names() == ["avellaneda_stoikov", "fixed", "glft"]
    assert layers.slot_layer("quote_models").id == "models"


def test_a_plugged_in_quote_model_is_built_by_name_and_follows_the_engine_defaults():
    class Tight:
        engine_params = ("half_spread_bps",)

        def __init__(self, half_spread_bps=1.0, extra=0.0):
            self.half, self.extra = half_spread_bps, extra

        def depths(self, s):
            return Depths(self.half + self.extra, self.half)

    layers.plug("quote_models", "tight_test", Tight)
    try:
        model = make_quote_model("tight_test", half_spread_bps=4.0, vol_k=9.0)
        assert model.depths(state()) == Depths(4.0, 4.0)  # vol_k is not on its list
        spec = {"name": "tight_test", "params": {"half_spread_bps": 2.0, "extra": 0.5}}
        assert make_quote_model(spec, half_spread_bps=4.0).depths(state()) == Depths(2.5, 2.0)
        with pytest.raises(PluginError):
            layers.plug("quote_models", "fixed", Tight)  # no replacing a built-in
    finally:
        layers.unplug("quote_models", "tight_test")
    with pytest.raises(PluginError, match="unknown quote model"):
        make_quote_model("tight_test")
    for bad in ({"name": "fixed", "extra": 1}, {"params": {}}, 3):
        with pytest.raises(ValueError):
            make_quote_model(bad)  # type: ignore[arg-type]


# -- adverse selection ------------------------------------------------------------------------


def book(**kw) -> AdverseSelectionBook:
    return AdverseSelectionBook(horizon_ns=SEC, **{"half_life_fills": 50, **kw})


def test_with_no_fills_the_premium_is_the_prior():
    b = book(prior_bps=0.8)
    assert b.premium(1, 0.0) == pytest.approx(0.8) and b.premium(-1, -0.9) == pytest.approx(0.8)
    assert book().premium(1, 0.0) == 0.0
    assert book(prior_bps=2.0, prior_fills=0.0).premium(1, 0.0) == 2.0  # no weight, no fills


def test_a_fill_is_scored_only_after_the_horizon():
    b = book()
    b.on_fill(0, 1, 100.0, 0.0)
    assert b.mature(SEC - 1, 99.0) == 0 and b.premium(1, 0.0) == 0.0
    assert b.mature(SEC, 99.9) == 1  # the market fell 10 bps after a buy
    assert b.premium(1, 0.0) > 0.0 and b.premium(-1, 0.0) == 0.0


def test_the_premium_is_shrunk_toward_the_pool_and_converges_with_count():
    b = book(buckets=3, prior_fills=4.0)
    for i in range(40):  # buys in the middle bin lose 4 bps after 1 s
        b.on_fill(i * 2 * SEC, 1, 100.0, 0.0)
        b.mature(i * 2 * SEC + SEC, 100.0 * (1 - 4e-4))
    mid_bin = b.premium(1, 0.0)
    assert mid_bin == pytest.approx(4.0, abs=0.5)
    # one adverse fill of 10 bps in the lowest bin: shrunk toward the pooled 4 bps, not 10
    b.on_fill(100 * SEC, 1, 100.0, -0.9)
    b.mature(101 * SEC, 100.0 * (1 - 10e-4))
    low = b.premium(1, -0.9)
    assert 4.0 < low < 6.0
    assert b.count(1, -0.9) == pytest.approx(1.0)
    # an unseen bin falls back to the pooled estimate
    assert b.premium(1, 0.9) == pytest.approx(b.premium(1, 0.9)) and 3.5 < b.premium(1, 0.9) < 5.0
    # a favourable drift gives no premium, and the sides are separate
    for i in range(30):
        b.on_fill((200 + 2 * i) * SEC, -1, 100.0, 0.0)
        b.mature((201 + 2 * i) * SEC, 100.0 * (1 - 5e-4))  # sells gain when the price falls
    assert b.premium(-1, 0.0) == 0.0


def test_ewma_forgets_with_the_half_life():
    b = book(half_life_fills=5, prior_fills=0.0)
    for i in range(60):
        b.on_fill(i * 2 * SEC, 1, 100.0, 0.0)
        b.mature(i * 2 * SEC + SEC, 100.0 * (1 - (8e-4 if i < 30 else 1e-4)))
    assert b.premium(1, 0.0) == pytest.approx(1.0, abs=0.25)


def test_adverse_book_rejects_bad_settings():
    for kwargs in ({"buckets": 0}, {"half_life_fills": 0.0}, {"prior_bps": -1.0}):
        with pytest.raises(ValueError):
            AdverseSelectionBook(horizon_ns=SEC, **kwargs)
    with pytest.raises(ValueError):
        AdverseSelectionBook(horizon_ns=0)
    assert book(buckets=4).bucket(float("nan")) == 2
    assert [book(buckets=3).bucket(x) for x in (-1.0, -0.2, 0.2, 1.0, 5.0)] == [0, 1, 1, 2, 2]


# -- guards -----------------------------------------------------------------------------------


def test_lead_guard_pulls_the_side_a_stale_quote_would_be_hit_on():
    guard = LeadGuard(2.0, 100_000_000)
    ms = 1_000_000
    assert guard.update(0, 1000.0, 1000.0) == (False, False)  # history shorter than the window
    assert guard.update(50 * ms, 1000.0, 1000.0) == (False, False)
    assert guard.update(120 * ms, 1000.3, 1000.0) == (False, True)  # reference +3 bps: pull the ask
    assert guard.lead_bps == pytest.approx(3.0, abs=0.01)
    assert guard.update(130 * ms, 1000.3, 1000.3) == (False, False)  # the traded mid caught up
    assert guard.update(300 * ms, 999.7, 1000.3) == (True, False)  # reference -6 bps: pull the bid
    assert guard.trips == 2
    with pytest.raises(ValueError):
        LeadGuard(0.0, 1)


def test_flicker_guard_trips_on_flips_and_on_book_trade_disagreement():
    guard = FlickerGuard(window_s=2.0, flips=3, imbalance=0.5, trade=0.3, hold_s=1.0)
    assert guard.update(0, 0.8, 0.0) is False
    # the book flips bid-heavy / ask-heavy three times inside two seconds: flicker
    out = [guard.update(int(t * SEC), v, 0.0) for t, v in ((0.2, -0.8), (0.4, 0.8), (0.6, -0.8))]
    assert out == [False, False, True] and guard.flicker_trips == 1
    assert guard.update(int(1.4 * SEC), 0.1, 0.0) is True  # held for hold_s
    assert guard.update(int(1.7 * SEC), 0.1, 0.0) is False
    # a bid-heavy book while sellers hit it
    quiet = FlickerGuard(hold_s=0.0)
    assert quiet.update(0, 0.9, -0.6) is True and quiet.split_trips == 1
    assert quiet.update(SEC, 0.9, 0.6) is False  # they agree
    assert quiet.update(2 * SEC, 0.2, -0.9) is False  # the book is not one-sided enough


def test_pending_fence_blocks_while_an_order_of_the_side_is_unreconciled():
    fence = PendingFence(True)
    assert fence.blocked(0) is False and fence.blocked(1) is True and fence.blocks == 1
    off = PendingFence(False)
    assert off.blocked(3) is False and off.blocks == 0


# -- online intensity -------------------------------------------------------------------------


def test_online_intensity_recovers_a_planted_decay_and_falls_back_before_enough_fills():
    rng = random.Random(7)
    a_true, k_true = 0.4, 0.6
    fit = OnlineIntensity(window_s=7200, block_s=60, bin_bps=0.5, min_fills=30)
    assert fit.current is None
    now = 0
    for _ in range(7200):  # seconds; the depth of the one quote moves around 1..6 bps
        depth = rng.uniform(0.5, 6.0)
        fit.expose(now, depth, None)
        now += SEC
        if rng.random() < a_true * math.exp(-k_true * depth):
            fit.fill(1)
        fit.expose(now, depth, None)
    assert fit.current is not None
    a, k = fit.current
    assert k == pytest.approx(k_true, rel=0.25) and a == pytest.approx(a_true, rel=0.35)
    fresh = OnlineIntensity(min_fills=1000)
    for i in range(200):
        fresh.expose(i * SEC, 1.0, 1.0)
        fresh.fill(1)
    assert fresh.current is None  # too few fills for its own threshold


def test_online_intensity_drops_its_fit_when_the_window_runs_out_of_fills():
    """Ten minutes with fills at 1 and 3 bps give a fit; after a window (10 minutes) without a
    fill the window holds no fills, so the quote model must fall back to its prior."""
    fit = OnlineIntensity(window_s=600, block_s=60, bin_bps=0.5, min_fills=10)
    for i in range(600):
        depth = 1.0 if i % 2 else 3.0
        fit.expose(i * SEC, depth, depth)
        if (i % 2 and i % 5 == 1) or (not i % 2 and i % 23 == 0):
            fit.fill(1 if i % 2 else -1)
    assert fit.current is not None
    for i in range(600, 600 + 660):
        fit.expose(i * SEC, 1.0, 1.0)
    assert fit.current is None


def test_online_intensity_rejects_bad_settings():
    for kwargs in ({"window_s": 0.0}, {"block_s": 1e9}, {"min_fills": 1}, {"bin_bps": -1.0}):
        with pytest.raises(ValueError):
            OnlineIntensity(**kwargs)


# -- the signal feed --------------------------------------------------------------------------


def test_signal_feed_gives_cont_kukanov_stoikov_ofi_and_queue_imbalance():
    feed = SignalFeed(("ofi", "queue_imbalance", "trade_imbalance"), sample_ms=100, window_ms=200)
    ms = 1_000_000
    feed.touch(0, 100, 5, 101, 3)
    assert feed.advance(0) is None  # the grid starts at the first two-sided book
    feed.advance(0)
    # bid size 5 -> 7 (+2), then the ask moves up 101 -> 102 with 3 left behind (+3 for
    # asks moving away), then the bid price rises 100 -> 101: +new size 4
    feed.touch(50 * ms, 100, 7, 101, 3)
    feed.touch(60 * ms, 100, 7, 102, 6)
    feed.touch(70 * ms, 101, 4, 102, 6)
    feed.trade(80 * ms, 1, 5)
    feed.trade(85 * ms, -1, 1)
    first = feed.advance(100 * ms)
    assert first is not None and first[0] == 100 * ms
    assert first[1]["queue_imbalance"] == pytest.approx((4 - 6) / 10)
    second = feed.advance(200 * ms)  # window = two grid steps: 0..200 ms
    assert second is not None
    # ofi: +2 (bid size) ; ask 101 -> 102: flow = -q_new(a1<=a0 false) + q_old(a1>=a0 true) = +3;
    # bid 100 -> 101: flow = +q_new = +4;  total 9
    assert second[1]["ofi"] == pytest.approx(9.0)
    assert second[1]["trade_imbalance"] == pytest.approx((5 - 1) / 6)


def test_signal_feed_ref_lead_moves_with_the_reference_beyond_the_traded_mid():
    feed = SignalFeed(("ref_lead",), sample_ms=100, window_ms=200)
    ms = 1_000_000
    feed.touch(0, 1000, 5, 1001, 5)
    feed.ref(0, 20000, 20001)
    feed.advance(0)
    feed.advance(100 * ms)
    feed.ref(150 * ms, 20020, 20021)  # the reference rises 10 bps, the traded book does not
    sample = feed.advance(300 * ms)
    assert sample is not None and sample[1]["ref_lead"] == pytest.approx(10.0, abs=0.2)


def test_quote_state_requires_a_positive_inventory_limit():
    for bad in (0.0, -1.0, float("nan"), float("inf"), None):
        with pytest.raises(ValueError, match="max_inventory"):
            state(max_inventory=bad)
    # a zero limit used to surface as a ZeroDivisionError inside the skew of the model
    model = FixedQuotes(half_spread_bps=3.0, skew_bps=3.0)
    assert model.depths(state(inventory=1.0, max_inventory=2.0)).bid is not None


def test_maker_kit_rejects_a_zero_inventory_limit_with_a_clear_error():
    kit = MakerKit(quote_model="fixed")
    kwargs = dict(
        fair=50_000.0, sigma_bps=2.0, vol_bps=0.0, inventory=0.0, size=1.0, tick=1.0, fee_bps=0.0,
        imbalance=0.0,
    )  # fmt: skip
    assert kit.depths(max_inventory=5.0, **kwargs).bid is not None
    with pytest.raises(ValueError, match="max_inventory must be positive"):
        kit.depths(max_inventory=0.0, **kwargs)


# -- the kit ----------------------------------------------------------------------------------


def test_kit_validates_every_section_and_lists_what_it_needs():
    assert not MakerKit().active
    kit = MakerKit(
        quote_model="fixed",
        alpha={"signals": ["ref_lead"], "guard": False},
        as_premium={"horizon_s": 2.0, "prior_bps": 0.3},
        cancel_on_lead_bps=1.5,
        pending_fence=True,
    )
    assert kit.active and kit.feed_signals == ("ref_lead",) and kit.needs_sigma
    assert MakerKit(alpha={"signals": ["ref_lead"]}).guard is None  # the guard is opt-in
    assert MakerKit(alpha={"signals": ["ref_lead"], "guard": True}).feed_signals == (
        "ref_lead",
        "queue_imbalance",
        "trade_imbalance",
    )
    for kwargs in (
        {"alpha": {"signals": ["hawkes"]}},
        {"alpha": {"surprise": 1}},
        {"alpha": {"target": "later"}},
        {"as_premium": {"nope": 1}},
        {"cancel_on_lead_bps": -1.0},
        {"pending_fence": 1},
        {"quote_model": "nope"},
    ):
        with pytest.raises((ValueError, PluginError)):
            MakerKit(**kwargs)


def test_kit_params_and_tuning():
    kit = MakerKit(quote_model="glft", alpha={"signals": ["ref_lead"]}, as_premium=True)
    assert set(kit.params()) >= set(MakerKit.TUNABLE)
    assert kit.set_param("cancel_on_lead_bps", 2.0) == 2.0 and kit.lead is not None
    assert kit.set_param("cancel_on_lead_bps", 0.0) == 0.0 and kit.lead is None
    kit.set_param("alpha_cap_bps", 1.5)
    assert kit.alpha is not None and kit.alpha.cap_bps == 1.5
    kit.set_param("quote_gamma", 0.2)
    assert kit.model.gamma == 0.2  # type: ignore[union-attr]
    kit.set_param("as_prior_bps", 0.4)
    assert MakerKit(as_premium={"half_life_fills": 50}).params()["as_half_life_fills"] == 50.0
    assert kit.set_param("as_half_life_fills", 80.0) == 80.0
    assert kit.params()["as_prior_bps"] == 0.4 and kit.params()["as_half_life_fills"] == 80.0
    with pytest.raises(ValueError, match="not enabled"):
        MakerKit().set_param("alpha_cap_bps", 1.0)
    with pytest.raises(ValueError, match="not a kit parameter"):
        kit.set_param("nope", 1.0)
    with pytest.raises(ValueError):
        kit.set_param("pending_fence", 0.5)
