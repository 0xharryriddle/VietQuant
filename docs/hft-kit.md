---
description: "The HFT market-making kit: an alpha model, a quote-model slot (fixed, Avellaneda-Stoikov, GLFT), measured adverse selection, cancel-on-lead and an in-flight fence, shared by the event runtime's and the tick simulator's cross-venue makers, with a validation on recorded tapes that tuned on one tape and tested on three."
---

# The HFT market-making kit

The [cross-venue maker](cross-venue.md) quotes one venue around another venue's price. This page covers the parts
that sit around that price: a learned **alpha** on top of the fair value, a **quote model** that turns the maker's state
into the depth of each side, a measured **adverse-selection premium**, and two **guards**, cancel-on-lead and a fence
on orders in flight. Each is off by default. With all of them off, both makers quote exactly as before.

**What the validation shows, in one paragraph.** The kit was tuned on one recording (`rec3fix`, six hours) and tested,
with the setting frozen first, on three tapes it was not tuned on. The frozen kit setting **did not beat v2**, the
current setting of the cross-venue page: it lost on all three test tapes. One kit setting built on top of v2 and
run once on each test tape after those results were in beat v2 on two of them and was below it on the third. A
three-hour paper A/B of that setting against v2 in the Docker bot then measured no difference, and neither arm showed
an edge. Nothing here has run live. [The validation](#validation) has the protocol, the trial counts and every table.

## Where it sits

```text
 runtime  (events)   cross_venue_maker ──┐                      engines can differ in how they get
 engines  (ticks)    hft CrossVenueMaker ┤ same config keys      prices and fills, never in arithmetic
                       hft.kit.SignalFeed ┘ touch, ref, trades -> signal samples
 models   (sans-IO)  optimal.mm_kit.MakerKit
                       ├─ optimal.alpha_model     OnlineRidge, EmbargoedTarget, AlphaModel
                       ├─ optimal.quote_models    QuoteModel, fixed / avellaneda_stoikov / glft   (slot quote_models)
                       ├─ optimal.adverse         AdverseSelectionBook
                       ├─ optimal.online_intensity OnlineIntensity (A and k from own fills)
                       └─ optimal.mm_guards       LeadGuard, FlickerGuard, PendingFence
```

Everything arithmetic is in the `models` layer, standard library only, deterministic and sans-IO: it never reads a
clock, a socket or a file. `MakerKit` is the one object both engines call, so the two cannot drift apart; the
parity test in `tests/test_regime_maker.py` replays one tape through both with the kit on and
compares the orders. The signal feed (`vietquant.hft.kit.SignalFeed`) is an engines-layer helper that turns touch,
reference and trade events into the signals of the alpha. The runtime imports the kit lazily, so `import vietquant`
and a maker with the kit off do not load it. `vietquant layers check` enforces that imports only point down.

`quote_models` is a [slot](layers.md): a registry that resolves a name to a class. Plug your own in
[below](#plug-in-your-own-quote-model).

## The decision loop

Each time the maker wakes (a touch, reference or trade event), in this order. Notation: `R` is the reference mid, `M`
the traded mid, `F0` and `F` the fair value before and after the alpha term, `q` the inventory and `Q` its limit,
`sigma` the volatility in bps per square root of a second.

1. **Fair value.** `F0 = R * exp(b)`, with `b` a slow average of the log price difference (the
   [basis](cross-venue.md#the-maker)). With `alpha` on, `F = F0 * (1 + 1e-4 * alpha)`; otherwise `F = F0`.
2. **Alpha**, in bps, from signals `z` of the traded touch, its trades and the reference: `ofi`, `queue_imbalance`,
   `trade_imbalance`, `ref_lead`. A recursive ridge regression with forgetting `lam` and penalty `rho` on standardised
   signals learns `w` to minimise `sum_s lam^(t-s) * (y_s - w.z_s)^2 + rho * |w|^2`, and
   `alpha = clip(w.z, -cap, +cap)`. The label is `y = 1e4 * (M[t+h] / F0[t] - 1)`: the move of the traded mid over the
   horizon `h` beyond the fair value *before* the alpha term (`target: "residual"`; `"mid"` uses `M[t]` as the base).
   A sample is **embargoed**: it joins the training set only once its horizon has elapsed, so the model never learns
   from a label that overlaps the future of its own features. Until `warmup_s` and `min_obs` pass, `alpha = 0`.
3. **Pulls.** Cancel-on-lead: `lead = 1e4 * [(ln R[t] - ln R[t-w]) - (ln M[t] - ln M[t-w])]`, in bps, over the window
   `w`. If `lead > cancel_on_lead_bps` the ask is pulled; if `lead < -cancel_on_lead_bps` the bid is pulled: the
   reference moved first and a resting quote on that side is about to be run over.
4. **Depths.** The quote model returns `(d_bid, d_ask)` in bps of `F` from a `QuoteState`: fair value, volatility,
   inventory and its limit, maker fee, alpha, the premiums `pi_bid` and `pi_ask`, tick and size. The maker posts
   `F * (1 - 1e-4 * d_bid)` and `F * (1 + 1e-4 * d_ask)`, the bid rounded down and the ask up to the tick ladder, never
   through the touch; a depth of `None` leaves that side off.
5. **Hysteresis and fence.** A working order is replaced only when its target is `requote_ticks` or more away. With
   `pending_fence` on, a side that has an order in flight (placed or cancelled, answer not back) gets no new order.
6. **Fills** go back to the adverse-selection book.

### The quote models

Every model adds `quote_premium_weight * pi` to the half spread of each side and applies a **fee floor**: the half
spread around the reservation price is never below `max(0, maker_fee_bps + min_margin_bps)`.

| Name | Depths (bps of `F`) |
|---|---|
| `fixed` | The maker's own rule. Half spread `h = max(half_spread_bps, vol_k * vol)`; shifted fair value `F' = F * (1 - 1e-4 * skew_bps * q / Q)`; bid at `F' * (1 - 1e-4 * (h + w * pi_bid))`, ask at `F' * (1 + 1e-4 * (h + w * pi_ask))`, `w` the premium weight. With the floor not binding and no premium it is the default quote (a unit test checks it against the old formula). |
| `avellaneda_stoikov` | Avellaneda and Stoikov (2008): reservation price `F - q * gamma * sigma^2 * tau` (in bps), half spread `gamma * sigma^2 * tau / 2 + ln(1 + gamma / k) / gamma`, plus the premium, floor applied. `tau` is `horizon_s`. |
| `glft` | Guéant, Lehalle and Fernandez-Tapia, stationary closed form, by `vietquant.optimal.glft_asymptotic`, with one bp of price as the unit, order size as `Delta = 1` and `q` in orders. |

### Measured adverse selection

`AdverseSelectionBook` scores every own fill `h` later (`horizon_s`):
`drift = side * (M[t+h] / M[t] - 1) * 1e4` with `side = +1` for a buy, so a negative drift means the market moved
against the fill. It keeps an exponentially weighted mean per side and per bucket of the traded touch's queue
imbalance, shrunk from bucket to pooled side to `-prior_bps` with `prior_fills` pseudo-observations. The premium of a
side is `pi = max(0, -drift_hat)`. This is the Glosten-Milgrom reading: the part of the spread that pays for trading
against informed flow equals the expected post-fill drift.

## Parameters

Config of `cross_venue_maker` (event runtime) and of `CrossVenueMaker` in the tick simulator; the same names and
shapes. Unknown keys are refused.

| Key | Default | Meaning |
|---|---|---|
| `quote_model` | none (the maker's inline rule) | A name, or `{"name": N, "params": {...}}`, from the `quote_models` slot. |
| `alpha` | off | `{"signals", "horizon_s" 1.0, "forgetting" 0.9995, "ridge" 10, "cap_bps" 3, "warmup_s" 60, "min_obs" 30, "target" "residual", "guard" false, "sample_ms" 100, "window_ms" 1000}`. `signals` defaults to `["ref_lead", "queue_imbalance", "ofi"]`. `guard` turns on the flicker/disagreement guard, which zeroes the alpha term while it trips. |
| `as_premium` | off | `{"horizon_s" 1.0, "prior_bps" 0, "half_life_fills" 20, "buckets" 3, "prior_fills" 4}`. Acts through the `quote_model`, which adds the premium to the half spread. |
| `intensity` | off | `{"window_s" 3600, "block_s" 60, "bin_bps" 0.5, "min_fills" 30, "max_depth_bps" 30}`: fits `A` and `k` from the maker's own exposure and fills and hands them to `glft` and `avellaneda_stoikov`. |
| `cancel_on_lead_bps` | 0 (off) | Threshold of `lead` above. |
| `lead_window_ms` | 50 | The window `w`. |
| `pending_fence` | false | No new order on a side with one in flight. |

Parameters of the built-in quote models (all take `min_margin_bps` 0, `premium_weight` 1, `alpha_gate_bps` none,
`max_premium_bps` none and `maker_fee_bps` none = the engine's own):

| Model | Own parameters |
|---|---|
| `fixed` | `half_spread_bps` and `skew_bps` and `vol_k` (default: the maker's own) |
| `avellaneda_stoikov` | `gamma` 0.05, `k_bps` 0.7, `horizon_s` 10 |
| `glft` | `gamma` 0.05, `a` 0.05, `k_bps` 0.7, `xi` none |

`alpha_gate_bps` takes the bid off when `alpha < -gate` and the ask off when `alpha > gate`; `max_premium_bps` takes a
side off when its premium is that large. The tick simulator's `bt.fees.maker_bps` is 0 in a replay, so
set `maker_fee_bps` in the model's params when the floor should see the real fee.

### Tunable at run time

`CrossVenueMaker.TUNABLE` has nine more names, reachable from `/set` and `/ab` of the [bot](bot.md) (bounds in
`examples/bot/telegram.json`, session `xv`): `cancel_on_lead_bps`, `lead_window_ms`, `pending_fence`, `alpha_cap_bps`,
`as_prior_bps`, `as_half_life_fills`, `quote_min_margin_bps`, `quote_premium_weight`, `quote_gamma`. `params()` reports
0 for a component that is off, and setting one of a component that is off is refused, except
`cancel_on_lead_bps`, `lead_window_ms` and `pending_fence`, which switch their guards on.

The config `examples/live/paper_hft_kit.json` has the same feeds as `paper_cross_venue_maker.json`, v2 and the two
kit options of the last row of the [out-of-sample table](#out-of-sample), and no `run.duration_s`.

## Plug in your own quote model

A quote model is a class built as `cls(**params)` with `depths(state) -> (bid_depth_bps | None, ask_depth_bps | None)`.
Subclassing `QuoteModel` gives the premium, the fee floor and the side switches:

```python
from vietquant import layers
from vietquant.optimal.quote_models import QuoteModel, QuoteState, Depths


class Widen(QuoteModel):
    """Fixed half spread, widened by k times the volatility; no inventory skew."""

    def __init__(self, *, half_bps=3.0, k=0.5, **options):
        super().__init__(**options)
        self.half_bps, self.k = half_bps, k

    def depths(self, state: QuoteState) -> Depths:
        half = self.half_bps + self.k * state.vol_bps
        hb, ha = self.widths(state, half, half)  # premium added, fee floor applied
        return Depths(hb, ha)


layers.plug("quote_models", "widen", Widen)
```

Then `"quote_model": {"name": "widen", "params": {"half_bps": 3.0, "k": 0.5}}` in either maker's config. A package can
register it under the entry-point group `vietquant.quote_models` instead. The slot refuses to replace a built-in.
Run on 2026-12-11 with a state of volatility 2 bps and `maker_fee_bps` 1.5, the class above returns bid and ask depths
of 4.0 bps each.

## Validation

### Protocol

* **Tuning data:** one recording, `rec3fix`: 2026-12-08, six hours, Hyperliquid BTC and ETH with Binance USD-M as
  reference. Nothing else was used to choose a kit setting.
* **Test data, run once each with the frozen settings:** `paper1` (the paper session's tape, 2026-12-09, 4 h), `rec4`
  (2026-12-10, 3 h) and `dockrec1/fixed/2026-12-11` (the recording of the Docker bot session of 2026-12-11, 1.19 h).
  `rec4` and the last one were never used to choose anything. `paper1` was development data for v2 (see the
  [cross-venue page](cross-venue.md#how-they-were-chosen-and-on-which-data)), so v2 has seen it and the kit has not.
* **Simulator:** `HftBacktest`, risk-averse queue, 100 ms of order latency each way, 1.5 bps maker fee charged on every
  fill, quotes 0.021 BTC and 0.7 ETH, at most five quotes, `requote_ticks` 3. The feed-age guard
  (`max_feed_lag_ns`, on at 2 s by default since 2026-12-15) is off, as it did not exist when the settings were
  frozen; the totals at today's default follow the test table.
* **Runs:** the settings were frozen and first run on 2026-12-11. The tuning and test tables below, and the text
  that quotes them, are from a rerun on 2026-12-24 with the replay as it is now: a print and the book change of its
  exchange block in the right order, each print counted once (also one that arrives after the next block), and the
  engine and maker fixes of 2026-12-15 and 2026-12-23. The driver scripts ran outside the
  repository; with the code of 2026-12-11 they reproduce that day's `rec4` cells exactly. Nothing was chosen again.
  The largest change of a net is 12.9 USD in a test cell (kit_all on `rec4`, +12.7 → −0.2)
  and 35.9 USD in a tuning cell (lead 5 + `as1`, 46.8 → 82.7).
* **Rule, written before any kit run:** the kit setting is the one with the highest `rec3fix` net among settings with at
  least one kit component on. **Trials: 23 kit settings** (15 single components, 8 combinations), each on BTC and
  ETH, plus the baselines. Then **one frozen kit setting** was run on each test tape, together with two other
  declared settings and the baselines (six settings per tape, one run each).

### Tuning tape: 23 kit settings

All kit settings are on top of F1 (half spread 3.5 bps, skew 3.5, `requote_ticks` 3, no trend pull), `quote_model`
`fixed` with `maker_fee_bps` 1.5, except the two marked v2. Alpha: `ref_lead`, `queue_imbalance`, `ofi`, 1 s horizon,
cap 3 bps. `as1`: `as_premium` with a 1 s horizon. `lN`: `cancel_on_lead_bps` 5 with a 100 ms window (`l2`: 2 and 50 ms,
`l3`: 3 and 100). Net in USD after fees, both instruments, six hours (rerun, see the protocol).

| Setting | Fills B / E | Gross | Fees | **Net** | *t* (10 min) |
|---|---|---:|---:|---:|---:|
| old (2 bps) | 561 / 235 | 130.4 | 102.9 | 27.6 | 0.54 |
| v2 | 66 / 16 | 38.0 | 11.4 | 26.6 | 0.99 |
| F1 = `fixed` alone (the kit with nothing on is identical) | 183 / 46 | 105.4 | 26.2 | 79.2 | 2.24 |
| alpha | 207 / 54 | 119.6 | 31.8 | 87.8 | 2.65 |
| `as1` | 80 / 25 | 105.4 | 14.1 | 91.3 | 2.03 |
| `as_premium` 10 s | 90 / 17 | 65.0 | 11.7 | 53.3 | 2.08 |
| lead 2 bps, 50 ms | 166 / 48 | 103.2 | 24.7 | 78.5 | 2.13 |
| lead 3 bps, 100 ms | 172 / 46 | 104.3 | 24.8 | 79.5 | 1.99 |
| **lead 5 bps, 100 ms (chosen)** | 183 / 50 | 108.5 | 26.5 | **82.0** | 2.40 |
| `pending_fence` | 66 / 31 | 22.5 | 11.6 | 10.9 | 0.39 |
| `glft` gamma 0.005 | 191 / 57 | 74.4 | 29.1 | 45.3 | 2.11 |
| `glft` gamma 0.01 | 189 / 51 | 60.7 | 31.0 | 29.7 | 1.24 |
| `glft` gamma 0.02 | 205 / 66 | 41.8 | 34.7 | 7.1 | 0.35 |
| `avellaneda_stoikov` gamma 0.02 | 179 / 36 | 69.0 | 26.9 | 42.1 | 1.44 |
| `avellaneda_stoikov` gamma 0.04 | 172 / 41 | 31.3 | 28.5 | 2.8 | 0.13 |
| lead 5 + `as1` | 85 / 23 | 96.5 | 13.8 | 82.7 | 2.35 |
| lead 5 + fence | 66 / 36 | 19.6 | 11.4 | 8.3 | 0.29 |
| lead 5 + alpha | 207 / 48 | 123.5 | 31.1 | 92.4 | 2.90 |
| lead 2 + `as1` + fence | 29 / 15 | 11.3 | 5.5 | 5.8 | 0.10 |
| lead 5 + `as1` + alpha | 57 / 37 | 81.0 | 10.3 | 70.7 | 1.74 |
| lead 5 + `as1` + alpha + fence | 16 / 29 | 32.6 | 4.8 | 27.7 | 0.97 |
| v2 + lead 5 + `as1` | 34 / 11 | 81.1 | 6.4 | 74.7 | 1.68 |
| v2 + lead 5 + `as1` + alpha + fence | 16 / 5 | 42.0 | 3.1 | 38.9 | 0.95 |

The `glft` settings use `a` 0.05, `k_bps` 0.7 and `min_margin_bps` 2.0; the `avellaneda_stoikov` ones `k_bps` 0.7,
`horizon_s` 10 and the same margin. `glft` and `avellaneda_stoikov` take their `A`, `k` and `gamma` from the config;
the `intensity` fit is not used (see [below](#measurements-on-the-tuning-tape)). The `fixed` model on its own, with
nothing else on, equals F1 in every column of the table, as the unit test of the old formula says it should.

On 2026-12-11 no kit component on its own was above F1 (92.8), and lead 5 bps had the highest net of the kit settings
(89.7). The rerun says otherwise: `as1` (91.3), alpha (87.8) and the lead guards at 5 and 3 bps (82.0, 79.5) are above
F1's 79.2, and the highest kit setting is lead 5 + alpha (92.4), so the rule would pick that one today. Nothing was
chosen again: the frozen kit below is what was frozen. Gaps of this size on one tape of six hours do not rank these
settings.

Frozen before any test run, 2026-12-11 04:25 UTC: **the kit** = F1 + `fixed` + `cancel_on_lead_bps` 5,
`lead_window_ms` 100. Declared at the same time for the test tapes, not chosen on them: F1 alone, and **kit_all** =
the kit + `as_premium` (1 s) + `alpha` + `pending_fence`.

### Out of sample

Net is in USD after fees, marked to the last mid. *t* is the mean over the standard error of the net result of
10-minute blocks. Markouts are the mean signed move of the Hyperliquid mid after each fill, in bps, positive when the
market moved in favour of the maker. Max inventory is in units of the instrument. "Fills" counts fill events, so a
partial fill counts each time. Rows with `*` (kit on v2) were **not frozen**: that is one setting, picked from the
two v2-based settings of the table above for having the higher tuning-tape net, and run once per test tape after the
frozen results were known.

| Tape | Setting | Fills B / E | Turnover | Gross | Fees | Net BTC | Net ETH | **Net** | Markout 1 s / 10 s (BTC; ETH) | Max inv. BTC / ETH | Max DD BTC / ETH | *t* |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|
| `paper1` 4 h | old | 354 / 183 | 452,482 | −49.5 | 67.9 | −50.1 | −67.2 | **−117.3** | 3.61 / 0.63; 3.44 / 0.57 | 0.105 / 3.5 | 73.8 / 80.9 | −0.91 |
| | v2 | 78 / 40 | 106,223 | 18.4 | 15.9 | −8.0 | 10.4 | **2.4** | 3.30 / 1.80; 1.14 / −0.04 | 0.105 / 3.5 | 25.1 / 8.5 | −0.06 |
| | F1 | 111 / 66 | 145,171 | −101.1 | 21.8 | −65.0 | −57.9 | **−122.9** | 5.26 / 1.39; 5.96 / 1.02 | 0.105 / 4.2 | 80.3 / 80.3 | −1.03 |
| | **kit** | 111 / 65 | 143,063 | −102.5 | 21.5 | −65.0 | −59.0 | **−124.0** | 5.26 / 1.39; 6.48 / 0.96 | 0.105 / 4.2 | 80.3 / 82.1 | −1.03 |
| | kit_all | 57 / 42 | 70,958 | −32.1 | 10.6 | −0.6 | −42.1 | **−42.7** | 6.85 / −0.90; 10.90 / −0.19 | 0.105 / 3.5 | 50.6 / 62.5 | −1.03 |
| | v2 + lead 5 + `as1` * | 34 / 15 | 36,699 | 80.2 | 5.5 | 44.6 | 30.1 | **74.7** | 3.27 / 0.37; 0.64 / 0.20 | 0.105 / 3.5 | 45.0 / 12.8 | 1.22 |
| `rec4` 3 h | old | 211 / 113 | 235,179 | −22.5 | 35.3 | −40.1 | −17.7 | **−57.8** | 0.49 / −0.67; 0.25 / −0.17 | 0.115 / 3.1 | 50.5 / 23.4 | −1.67 |
| | v2 | 56 / 11 | 51,076 | 7.2 | 7.7 | 14.4 | −14.9 | **−0.5** | 0.87 / 1.79; 1.93 / 0.10 | 0.066 / 2.1 | 12.5 / 19.4 | −0.20 |
| | F1 | 95 / 22 | 77,244 | −14.2 | 11.6 | −8.7 | −17.1 | **−25.8** | 0.59 / −1.04; 0.73 / −2.00 | 0.101 / 2.1 | 25.7 / 19.9 | −1.38 |
| | **kit** | 93 / 24 | 77,268 | −12.7 | 11.6 | −7.8 | −16.5 | **−24.3** | 0.72 / −1.11; 1.21 / −1.21 | 0.101 / 2.1 | 24.8 / 19.3 | −1.38 |
| | kit_all | 40 / 6 | 31,598 | 4.5 | 4.7 | 4.3 | −4.6 | **−0.2** | 1.39 / 1.46; −0.28 / −3.40 | 0.059 / 1.4 | 14.6 / 8.8 | −0.36 |
| | v2 + lead 5 + `as1` * | 18 / 9 | 22,792 | 40.9 | 3.4 | 37.0 | 0.5 | **37.5** | 1.73 / 0.93; 1.76 / 1.11 | 0.067 / 0.7 | 16.4 / 8.3 | 1.82 |
| `dockrec1` 1.19 h | old | 55 / 47 | 90,422 | −20.8 | 13.6 | −13.1 | −21.2 | **−34.3** | 0.85 / −0.23; 0.62 / −1.01 | 0.105 / 3.3 | 18.0 / 24.2 | −1.88 |
| | v2 | 12 / 6 | 14,771 | 7.5 | 2.2 | 0.1 | 5.2 | **5.3** | 2.25 / 3.29; 0.63 / 0.69 | 0.063 / 2.1 | 12.2 / 12.7 | 0.66 |
| | F1 | 29 / 17 | 35,644 | −2.1 | 5.3 | −2.5 | −5.0 | **−7.4** | 1.19 / 0.34; −0.02 / −4.26 | 0.083 / 3.5 | 11.9 / 16.8 | −0.35 |
| | **kit** | 41 / 17 | 35,642 | −1.0 | 5.3 | −1.3 | −5.1 | **−6.4** | 2.30 / 5.59; −0.10 / −4.34 | 0.083 / 3.5 | 11.9 / 16.9 | −0.30 |
| | kit_all | 7 / 10 | 13,020 | −10.3 | 2.0 | −3.8 | −8.5 | **−12.3** | −0.20 / 1.73; 0.42 / −5.60 | 0.042 / 2.1 | 16.3 / 15.9 | −0.53 |
| | v2 + lead 5 + `as1` * | 11 / 5 | 12,764 | −1.3 | 1.9 | 2.2 | −5.4 | **−3.2** | 2.32 / 3.38; 0.76 / −0.50 | 0.063 / 0.7 | 15.2 / 12.7 | −0.08 |

Summed over the three test tapes (USD): old −209.4, F1 −156.1, **kit −154.7**, kit_all −55.2, **v2 +7.2**,
v2 + lead 5 + `as1` * +109.0.

With the feed-age guard at its default of 2 s, which a config gets today, the same settings make (net USD; `paper1`'s
Hyperliquid book is 12 s old most of the time, so the guard keeps v2 out of the market there, 7 fills in four hours):

| Tape | old | v2 | F1 | kit | kit_all | v2 + lead 5 + `as1` * |
|---|---:|---:|---:|---:|---:|---:|
| `paper1` | −103.5 | 7.9 | −61.1 | −60.9 | −7.2 | 7.9 |
| `rec4` | −69.1 | −24.6 | −40.9 | −44.6 | −19.3 | −9.8 |
| `dockrec1` | −14.4 | 0.1 | −9.5 | −12.4 | −12.3 | −1.9 |

What this says:

* **The frozen kit does not beat v2.** Its net is within about 1.5 USD of F1's on each tape (the guard pulled a side at
  3,826 to 22,817 wake-ups a tape, and the fills moved by a few). Its failure is F1's failure: a plain 3.5 bps maker
  beat v2 by 53 USD on the tuning tape and lost to it by 125 USD on `paper1`, 25 USD on `rec4` and 13 USD on
  `dockrec1`, where v2's trend pull kept it out of the way. The tuning tape did not show that.
* **kit_all** has about 2 to 3 times fewer fills than F1. It lost less than F1 on `paper1` and `rec4` and more on
  `dockrec1` (−12.3 against −7.4). No frozen kit setting is above zero on any test tape. It is below v2 on `paper1`
  and `dockrec1` and level with it on `rec4` (−0.2 against −0.5).
* **v2 + lead 5 + `as1`** beat v2 on `paper1` (+74.7 against +2.4) and `rec4` (+37.5 against −0.5) and was
  below it on `dockrec1` (−3.2 against +5.3), at 16 to 49 fills a tape. It was also higher than v2 on the tuning tape
  (+74.7 against +26.6). The block *t* of every test row is between −1.9 and 1.9, so none of these differences is
  established, and it was picked after the frozen results were known: it is the setting
  `examples/live/paper_hft_kit.json` runs, as a candidate for a live A/B against v2, not as a finding.
* Markouts are positive at 1 s for most settings and tapes. At 10 s F1 and the kit are negative on `rec4` for both
  instruments (−1.04 and −2.00 bps for F1, −1.11 and −1.21 for the kit, BTC and ETH) and for ETH on `dockrec1` (−4.26
  and −4.34), and kit_all is negative at 10 s on `paper1`: those fills are adversely selected beyond the first second.
* The `dockrec1` rows are a replay in the tick simulator, with its own latency and queue model, not the Docker session's
  own paper P&L.

### Paper A/B in the Docker bot

Run on 2026-12-11 from 04:48 to 07:50 UTC (3.04 hours). Both sessions ran in one Docker bot process ([bot guide](bot.md))
on the same feeds: Hyperliquid BTC and ETH book, quotes and trades, plus Binance USD-M quotes. They had the same paper
venue (risk-averse queue, 100 ms each way), the same sizes and the same risk limits:

* **A, `xv`:** v2 plus `count_resting`.
* **B, `kit`:** `examples/live/paper_hft_kit.json` plus `count_resting`. That is v2, `cancel_on_lead_bps` 5 within
  100 ms, and the adverse-selection premium at 1 s.

Each recording was checked with `vietquant live audit --fill-window 0.25 --provider-rules`, which compares fees with
the venue's schedule. Each session's equity was rebuilt from its fills and marked at the Hyperliquid mid every
10 minutes. The paired blocks were tested with `msprt_t` (τ 0.5), the default test of `/ab`.

| | A `xv` (v2) | B `kit` |
|---|---|---|
| Fills (all maker) | 23 | 24 |
| Turnover, USD | 22,260 | 23,342 |
| Fees, USD | 3.34 | 3.50 |
| Net P&L, USD | +29.81 | +31.19 |
| Max drawdown of equity at fills, USD | −2.54 | −2.16 |
| Markout 1 / 10 / 60 s, bps (*t*) | 4.09 (2.68) / 5.81 (3.34) / 4.91 (2.19) | 4.48 (2.42) / 5.45 (2.66) / 5.17 (2.16) |
| Peak position BTC / ETH | 0.0736 / 2.1 | 0.0526 / 3.5 |
| Audit | every check passes | one `reference_age` violation (below) |

There were 19 paired 10-minute blocks; the last one was 151 s. The arms differed in 3 of them. The mean difference B − A
is +0.07 USD a block (sd 0.41, *t* 0.78). The always-valid p-value is 1.0, and the 95 % confidence sequence for the
mean block difference is [−0.16, +0.13] USD.

What this says:

* **No difference was measured.** The two arms quoted the same prices almost all the time. The kit's cancel-on-lead
  pulled a side at 6,315 (BTC) and 6,665 (ETH) wake-ups, and that changed three blocks. The 1.38 USD in B's favour is
  noise at this sample size.
* **Neither arm shows an edge.** Until 07:28 both arms were slightly negative (−2.12 and −2.35 USD). Most of the profit
  came in the last 22 minutes:
  * two fills at 07:30 and 07:34, which the market then moved in favour of (+16.5 USD marked);
  * 11 and 12 fills during one fast move between 07:48:31 and 07:49:25.

  About 24 fills, half of them inside one minute, cannot separate skill from one price swing. The markouts come from
  fills bunched in time, so their *t* overstates the evidence.
* **The `reference_age` violation is a timing effect.** One order was sent when the Binance reference mid had not
  changed for 5.009 s, against a 5 s limit. The maker starts that clock when it processes the change; the audit starts
  it when the quote arrived. The event loop took about 10 ms to process the change.

**A first attempt was void.** The first A/B, started at 04:35 UTC, ran on a paper venue that let post-only orders fill
as taker against stale depth. So did the earlier Docker session of the same day (`dockrec1`, +42.17 USD paper).

* **Cause.** The Hyperliquid feed sends the best bid and offer every block and the depth about every half second. The
  post-only check read the quote, but matching read the older depth.
* **The audit flagged it.** On `dockrec1`, `fill_liquidity` had 343 violations in 907 fills, and `fill_market` had 136.
* **The fix.** The paper venue now keeps one book ([live trading](live.md#simulated-and-paper-venue)).
* **Replay check.** The `dockrec1` tape was replayed through the paper venue with v2, in backtest mode with the generic
  `crypto.perp` rules. Before the fix it gave 805 fills, 480 of them taker. After the fix it gave 76, all maker. The
  tick simulator gave 15 on the same tape then; it gives 18 today with the feed-age guard off, 11 with it at its
  default.

Paper results recorded with both channels before the fix are not evidence.

### Measurements on the tuning tape

Run on 2026-12-11 on `rec3fix` only, 1 s horizon, signals `ref_lead`, `queue_imbalance` and `ofi`, residual target:

* **The alpha predicts a little.** Its correlation with the realised 1 s residual is 0.33 on BTC and 0.39 on ETH, with a
  standard deviation of about 0.3 bps, so it is well under the 3 bps cap. The raw signals correlate *negatively* with the 1 s
  residual (`ref_lead` −0.18 and −0.19, `queue_imbalance` −0.26 and −0.31 on BTC and ETH): the residual is the traded
  mid's move beyond the fair value, so the fair value overshoots a little. Used as a quote shift
  the alpha made 87.8 against F1's 79.2 in the rerun of the table above (82.1 against 92.8 on 2026-12-11): one tape
  does not say whether it helps.
* **The flicker and disagreement guard does not help here.** It tripped on 30 to 78 % of samples, and the alpha's
  correlation was the same inside and outside the tripped state (BTC 0.33 and 0.33; ETH 0.36 and 0.41). It is
  therefore off by default (`"guard": false`). The tripping thresholds are a first guess, not tuned.
* **`intensity` does not identify well.** Fitting `A` and `k` to the maker's own exposure and fills on this tape gave a
  fit that failed or an implausible one (BTC, 3.5 bps: `A` = 0.0045, `k` = 0.0037; ETH, 2 bps: `A` = 0.0076,
  `k` = 0.028; BTC, 2 bps: no fit). The code is tested and shipped, but no setting here uses it.
* **The fence cuts fills by more than half** on this tape (66 / 31 against 183 / 46) and the net with it
  (10.9 against 79.2); with 100 ms each way a side is blocked for 200 ms or more after each order.

## What the principles say, and what the kit does with them

Jeff Yan's threads on running a crypto market maker are the design brief of the kit. Quoted from the unrolled
threads, re-read on 2026-12-11:

* **Fair price first.** "The spread is only so tight because of maker rebates. [...] So the spread is meaningless. All we
  know is that the fair price is within 2bps of the BBO" ([thread](https://threadreaderapp.com/thread/1630593056612446208.html),
  28 Feb 2023). The kit keeps the fair value (reference price plus basis, plus an optional alpha) apart from the
  quote model, which only decides depths.
* **Keep the first problem small.** "When getting started, only model, strategy, and latency should be part of the first
  problem class", with inventory management, sizing and hedging at 80/20
  ([thread](https://threadreaderapp.com/thread/1674922352860094465.html), 30 Jun 2023). The `fixed` model keeps the old
  linear skew; `avellaneda_stoikov` and `glft` are options, and on the tuning tape they were worse.
* **Measure.** "Compute markouts to determine if you have edge." (same thread). Every table above carries markouts, and
  the adverse-selection book measures them online.
* **Manipulation.** "The 80/20 when starting off is to detect it and then turn trading off automatically";
  "resting orders predict future price returns"; "trade messages are more informative than book updates. Especially
  when book and trade messages align" ([thread](https://threadreaderapp.com/thread/1640008280457248768.html),
  26 Mar 2023). The `FlickerGuard` does that for the book-imbalance signal; here it did not help (above).
* **Test live.** "In my experience there is real alpha in live testing well."
  ([thread](https://threadreaderapp.com/thread/1658249121520832512.html), 15 May 2023). That is why the last
  setting ran as a paper A/B against v2 ([above](#paper-ab-in-the-docker-bot)) before anything else was claimed.

## Limits

* One tuning tape of six hours, three test tapes of 1.2 to 4 hours, one simulator. Every `t` of an out-of-sample row is
  between −1.9 and 1.9; the comparison between the settings is not statistically established.
* The replay does not model market impact, the venue's real queue priority, or the venue's real ordering of
  cancels; simulated latency is a constant 100 ms each way.
* `paper1` was development data for v2, so it favours v2 against the frozen kit.
* The kit's setting that wins out of sample was chosen after the frozen one lost. Its number of trials on test tapes is
  one setting, one run per tape, and the tuning-tape choice between the two v2-based settings is made from two runs.
* `intensity` and the flicker guard are delivered and tested but not shown to help.
* Nothing in this page is a live result. The paper A/B is three hours and about 24 fills an arm; it rules out a large
  difference between the arms, not a small one.
