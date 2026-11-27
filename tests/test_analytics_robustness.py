from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant.research.robustness import (
    ablate,
    execution_sensitivity,
    mirror_ohlc,
    ohlc_robustness,
    permutation_search_test,
    perturb_ohlc,
    random_signal_baseline,
    resample_bars,
)


def make_bars(
    n: int, seed: int, drift: float = 0.0005, phi: float = 0.0, vol: float = 0.01
) -> dict:
    rng = random.Random(seed)
    close = [100.0]
    prev_r = 0.0
    bars = {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0], "volume": [1000.0]}
    for _ in range(1, n):
        r = drift + phi * prev_r + rng.gauss(0, vol)
        prev_r = r
        o = close[-1] * (1 + rng.gauss(0, vol / 3))
        c = close[-1] * (1 + r)
        bars["open"].append(o)
        bars["close"].append(c)
        bars["high"].append(max(o, c) * (1 + abs(rng.gauss(0, vol / 3))))
        bars["low"].append(min(o, c) * (1 - abs(rng.gauss(0, vol / 3))))
        bars["volume"].append(1000.0 + rng.random() * 100)
        close.append(c)
    return bars


def simple(close):
    return [b / a - 1 for a, b in zip(close, close[1:], strict=False)]


def sharpe(r):
    return statistics.fmean(r) / statistics.stdev(r)


def momentum_search(bars):
    """Best-of-grid objective: Sharpe of 'long if the last L returns sum > 0' strategies."""
    r = simple(bars["close"])
    out = {}
    for lookback in (2, 5, 10, 20, 40):
        pnl = []
        for t in range(lookback, len(r)):
            signal = 1.0 if sum(r[t - lookback : t]) > 0 else -1.0
            pnl.append(signal * r[t])
        out[f"L{lookback}"] = sharpe(pnl)
    return out


def test_mirror_flips_buy_and_hold_sharpe_exactly() -> None:
    bars = make_bars(300, 1)
    mirrored = mirror_ohlc(bars)
    r, m = simple(bars["close"]), simple(mirrored["close"])
    assert m == pytest.approx([-x for x in r], abs=1e-12)
    assert sharpe(m) == pytest.approx(-sharpe(r), rel=1e-9)
    assert math.prod(1 + x for x in m) != math.prod(1 + x for x in r)
    for i in range(len(bars["close"])):
        assert mirrored["low"][i] <= min(mirrored["open"][i], mirrored["close"][i]) + 1e-9
        assert mirrored["high"][i] >= max(mirrored["open"][i], mirrored["close"][i]) - 1e-9
    assert mirrored["volume"] == bars["volume"]
    assert mirrored["close"][0] == bars["close"][0]
    with pytest.raises(ValueError, match="100%"):
        mirror_ohlc({"close": [1.0, 2.5, 2.6]})


def test_shuffle_keeps_bars_valid_and_the_compounded_total() -> None:
    bars = make_bars(200, 2)
    shuffled = resample_bars(bars, "shuffle", seed=5)
    assert len(shuffled["close"]) == 200 and shuffled["close"][0] == bars["close"][0]
    assert shuffled["close"][-1] == pytest.approx(bars["close"][-1])
    assert shuffled["close"] != bars["close"]
    assert sorted(simple(shuffled["close"])) == pytest.approx(sorted(simple(bars["close"])))
    assert sorted(shuffled["volume"][1:]) == sorted(bars["volume"][1:])
    for i in range(1, 200):
        assert shuffled["low"][i] <= min(shuffled["open"][i], shuffled["close"][i]) + 1e-9
        assert shuffled["high"][i] >= max(shuffled["open"][i], shuffled["close"][i]) - 1e-9
    assert resample_bars(bars, "shuffle", seed=5) == shuffled
    assert resample_bars(bars, "shuffle", seed=6) != shuffled


def test_block_resampling_keeps_runs_of_consecutive_bars() -> None:
    bars = make_bars(120, 3)
    out = resample_bars(bars, "block", block=10, seed=1)
    assert len(out["close"]) == 120
    rel_in = simple(bars["close"])
    rel_out = simple(out["close"])
    # every output return from the first block lies in the original series as a run of 10
    first = rel_out[:10]
    assert any(rel_in[(s + k) % 119] == pytest.approx(first[k]) for s in range(119) for k in [0])
    runs = [
        s
        for s in range(119)
        if all(rel_in[(s + k) % 119] == pytest.approx(first[k]) for k in range(10))
    ]
    assert runs
    with pytest.raises(ValueError, match="block"):
        resample_bars(bars, "block", block=500)
    with pytest.raises(ValueError, match="scheme"):
        resample_bars(bars, "bogus")
    assert resample_bars(bars, "mirror") == mirror_ohlc(bars)


def test_permutation_search_test_has_nominal_size_without_edge() -> None:
    rejections = 0
    runs = 120
    for seed in range(runs):
        bars = make_bars(120, 1000 + seed, drift=0.0, phi=0.0)
        result = permutation_search_test(
            momentum_search, bars, n_perm=39, scheme="shuffle", seed=seed
        )
        rejections += result.p_value <= 0.05
    # exact size is 2/40 = 5%; allow +-3 binomial sigmas of 120 runs
    assert 0.0 < rejections / runs <= 0.12


def test_permutation_search_test_rejects_when_serial_structure_exists() -> None:
    bars = make_bars(500, 7, drift=0.0, phi=0.35, vol=0.01)
    result = permutation_search_test(momentum_search, bars, n_perm=49, seed=1)
    assert result.p_value == pytest.approx(1 / 50)
    assert result.observed > max(result.null["best"])
    assert result.observed_key in {"L2", "L5", "L10", "L20", "L40"}
    assert len(result.null) == 49 and set(result.null.columns) == {"perm", "best", "best_key"}
    block = permutation_search_test(momentum_search, bars, n_perm=29, scheme="block", seed=1)
    # blocks keep the short-range autocorrelation the rule exploits, so they cannot reject it
    assert block.p_value > result.p_value
    again = permutation_search_test(momentum_search, bars, n_perm=49, seed=1)
    assert again.null == result.null


def test_mirror_scheme_is_a_single_direction_check() -> None:
    bars = make_bars(200, 8, drift=0.002)

    def buy_and_hold(b):
        return sharpe(simple(b["close"]))

    result = permutation_search_test(buy_and_hold, bars, scheme="mirror")
    assert result.n_perm == 1
    assert result.null["best"][0] == pytest.approx(-result.observed)
    assert result.p_value == pytest.approx(1 / 2)  # a positive Sharpe beats its mirror
    flipped = permutation_search_test(lambda b: -buy_and_hold(b), bars, scheme="mirror")
    assert flipped.p_value == 1.0


def test_permutation_search_validation() -> None:
    bars = make_bars(50, 9)
    with pytest.raises(ValueError):
        permutation_search_test(momentum_search, bars, n_perm=0)
    with pytest.raises(ValueError):
        permutation_search_test(momentum_search, bars, scheme="x")
    with pytest.raises(ValueError, match="valid candidate"):
        permutation_search_test(lambda b: {"a": float("nan")}, bars, n_perm=2)
    with pytest.raises(TypeError):
        permutation_search_test(lambda b: "x", bars, n_perm=2)
    with pytest.raises(ValueError, match="close"):
        resample_bars({"open": [1.0, 2.0, 3.0]})


def test_execution_sensitivity_table() -> None:
    table = execution_sensitivity(
        lambda delay, fee_scale: {"sharpe": 2.0 - 0.5 * delay - 0.1 * fee_scale, "n": 10.0},
        delays=(0, 1),
        fee_scales=(1.0, 5.0),
    )
    assert table.columns == ("delay", "fee_scale", "sharpe", "n")
    assert list(zip(table["delay"], table["fee_scale"], strict=False)) == [
        (0, 1.0),
        (0, 5.0),
        (1, 1.0),
        (1, 5.0),
    ]
    assert table["sharpe"] == pytest.approx((1.9, 1.5, 1.4, 1.0))
    scalar = execution_sensitivity(
        lambda delay, fee_scale: delay + fee_scale, delays=(0,), fee_scales=(2,)
    )
    assert scalar.columns == ("delay", "fee_scale", "value") and scalar["value"] == (2.0,)
    with pytest.raises(ValueError):
        execution_sensitivity(lambda delay, fee_scale: 0.0, delays=(-1,))
    with pytest.raises(ValueError):
        execution_sensitivity(lambda delay, fee_scale: 0.0, fee_scales=())


def test_random_signal_baseline_closed_form_with_constant_returns() -> None:
    returns = [0.01] * 60
    res = random_signal_baseline(returns, 3, 5, n=20, cost=0.001, seed=1)
    expected = (1.01 - 0.001) ** 6 * 1.01**9 - 1  # three trades of 5 bars, entry+exit cost on a bar
    assert res.null["value"] == pytest.approx([expected] * 20)
    assert res.std == pytest.approx(0.0, abs=1e-12) and res.p_value is None
    short = random_signal_baseline(returns, 2, [4, 6], n=5, side=-1, seed=2)
    assert short.mean == pytest.approx(0.99**10 - 1)
    mean_stat = random_signal_baseline(returns, 2, 3, n=5, statistic="mean", seed=3)
    assert mean_stat.mean == pytest.approx(0.01 * 6 / 60)


def test_random_signal_baseline_pvalue_is_uniform_for_random_timing() -> None:
    rng = random.Random(4)
    returns = [rng.gauss(0, 0.01) for _ in range(150)]
    rejections = 0
    runs = 150
    for k in range(runs):
        observed = random_signal_baseline(returns, 6, 4, n=1, seed=10_000 + k).null["value"][0]
        rejections += (
            random_signal_baseline(returns, 6, 4, n=39, observed=observed, seed=k).p_value <= 0.05
        )
    assert 0.0 < rejections / runs <= 0.12


def test_random_signal_baseline_detects_perfect_timing() -> None:
    rng = random.Random(5)
    returns = [rng.gauss(0, 0.01) for _ in range(200)]
    best = sorted(range(200), key=returns.__getitem__)[-10:]
    perfect = math.prod(1 + returns[i] for i in best) - 1  # ten best single-bar trades
    res = random_signal_baseline(returns, 10, 1, n=99, observed=perfect, seed=1)
    assert res.p_value == pytest.approx(1 / 100)
    for bad in ({"n": 0}, {"side": 2}, {"cost": -1.0}):
        with pytest.raises(ValueError):
            random_signal_baseline(returns, 10, 1, **{"n": 5, **bad})
    with pytest.raises(ValueError, match="fit"):
        random_signal_baseline(returns, 10, 30)
    with pytest.raises(ValueError, match="statistic"):
        random_signal_baseline(returns, 2, 2, statistic="nope")


def test_ablate_measures_each_filter_by_removal() -> None:
    weights = {"trend": 2.0, "volume": 0.5, "calm": -0.25}

    def run(active):
        return {"score": sum(weights[f] for f in active), "n": float(len(active))}

    table = ablate(run, list(weights), include_only=True)
    rows = {r["variant"]: r for r in table.rows()}
    assert rows["all"]["score"] == pytest.approx(2.25) and rows["all"]["score_delta"] == 0.0
    assert rows["without:trend"]["score_delta"] == pytest.approx(-2.0)
    assert rows["without:calm"]["score_delta"] == pytest.approx(0.25)
    assert rows["only:volume"]["score"] == pytest.approx(0.5)
    assert rows["none"]["active"] == "" and rows["none"]["score"] == 0.0
    assert ablate(lambda a: float(len(a)), ["a", "b"]).columns[:3] == ("variant", "active", "value")
    with pytest.raises(ValueError):
        ablate(run, ["a", "a"])
    with pytest.raises(ValueError):
        ablate(run, [])


def test_perturb_ohlc_keeps_bars_valid_and_is_seeded() -> None:
    bars = make_bars(150, 10)
    out = perturb_ohlc(bars, 0.2, "range", seed=3)
    assert out["high"] == bars["high"] and out["low"] == bars["low"]
    assert out["close"] != bars["close"]
    for i in range(150):
        assert out["low"][i] <= out["open"][i] <= out["high"][i]
        assert out["low"][i] <= out["close"][i] <= out["high"][i]
    assert perturb_ohlc(bars, 0.2, "range", seed=3) == out
    assert perturb_ohlc(bars, 0.0) == {k: [float(x) for x in v] for k, v in bars.items()}
    pct = perturb_ohlc(bars, 0.01, "pct", seed=1)
    assert all(pct["high"][i] >= max(pct["open"][i], pct["close"][i]) for i in range(150))
    assert all(pct["low"][i] <= min(pct["open"][i], pct["close"][i]) for i in range(150))
    with pytest.raises(ValueError):
        perturb_ohlc(bars, 0.1, "bogus")
    with pytest.raises(ValueError, match="open, high"):
        perturb_ohlc({"close": [1.0, 2.0, 3.0]}, 0.1)


def test_ohlc_robustness_table() -> None:
    bars = make_bars(200, 11, drift=0.003)

    def total_return(b):
        return b["close"][-1] / b["close"][0] - 1

    table = ohlc_robustness(total_return, bars, noises=(0.0, 0.3), n=15, seed=2)
    rows = {r["scenario"]: r for r in table.rows()}
    assert set(rows) == {"original", "mirror", "noise:0", "noise:0.3"}
    assert rows["original"]["mean"] == pytest.approx(total_return(bars))
    assert rows["mirror"]["mean"] < 0 < rows["original"]["mean"]
    assert rows["noise:0"]["std"] == pytest.approx(0.0, abs=1e-12)
    assert rows["noise:0"]["mean"] == pytest.approx(total_return(bars))
    assert rows["noise:0.3"]["n"] == 15 and rows["noise:0.3"]["std"] > 0.0
    assert rows["noise:0.3"]["p05"] <= rows["noise:0.3"]["p50"] <= rows["noise:0.3"]["p95"]
    keyed = ohlc_robustness(
        lambda b: {"a": 1.0, "b": 5.0}, bars, noises=(), mirror=False, metric="a"
    )
    assert keyed["mean"] == (1.0,)
    with pytest.raises(ValueError, match="no key"):
        ohlc_robustness(lambda b: {"a": 1.0}, bars, metric="zzz")
