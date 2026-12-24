from __future__ import annotations

import math
import random

import pytest

from vietquant.stats import (
    acf,
    acf_table,
    chi2_sf,
    expanding_percentile_rank,
    ljung_box,
    normal_cdf,
    normal_ppf,
    normal_sf,
    pacf,
    rolling_percentile_rank,
    t_sf,
)


def white_noise(n, seed=1):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


def ar1(phi, n, seed=2):
    rng = random.Random(seed)
    x, out = 0.0, []
    for _ in range(n):
        x = phi * x + rng.gauss(0.0, 1.0)
        out.append(x)
    return out


# ------------------------------------------------------------------ distributions


def test_normal_functions_known_values():
    assert normal_cdf(0.0) == pytest.approx(0.5)
    assert normal_cdf(1.96) == pytest.approx(0.9750021048517795, abs=1e-12)
    assert normal_sf(1.96) == pytest.approx(1 - 0.9750021048517795, abs=1e-12)
    assert normal_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-9)
    assert normal_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    for p in (1e-6, 0.01, 0.3, 0.9, 0.999999):
        assert normal_cdf(normal_ppf(p)) == pytest.approx(p, rel=1e-9)
    for bad in (0.0, 1.0, -0.1, 2.0):
        with pytest.raises(ValueError):
            normal_ppf(bad)


def test_chi2_and_t_survival_known_values():
    assert chi2_sf(3.841458820694124, 1) == pytest.approx(0.05, abs=1e-9)
    assert chi2_sf(5.991464547107979, 2) == pytest.approx(0.05, abs=1e-9)
    assert chi2_sf(18.307038053275146, 10) == pytest.approx(0.05, abs=1e-9)
    assert chi2_sf(0.0, 3) == 1.0
    assert chi2_sf(2.0, 2) == pytest.approx(math.exp(-1.0), abs=1e-12)  # df=2: exp(-x/2)
    assert t_sf(0.0, 5) == pytest.approx(0.5)
    assert t_sf(2.228138851986274, 10) == pytest.approx(0.025, abs=1e-9)
    assert t_sf(-2.228138851986274, 10) == pytest.approx(0.975, abs=1e-9)
    assert t_sf(1.0, 1) == pytest.approx(0.25, abs=1e-12)  # Cauchy
    assert t_sf(1.96, 1e6) == pytest.approx(0.0249979, abs=1e-6)  # -> normal
    for bad in (0, -1):
        with pytest.raises(ValueError):
            chi2_sf(1.0, bad)
        with pytest.raises(ValueError):
            t_sf(1.0, bad)


# ------------------------------------------------------------------ acf / pacf / Ljung-Box


def test_acf_hand_values():
    r = acf([1, 2, 3, 4, 5], 2)
    assert r == pytest.approx([1.0, 0.4, -0.1])


def test_acf_white_noise_within_bartlett_bands_and_ar1_decay():
    r = acf(white_noise(5000), 10)
    assert all(abs(v) < 0.06 for v in r[1:])
    r = acf(ar1(0.6, 20000), 4)
    for k in range(1, 5):
        assert r[k] == pytest.approx(0.6**k, abs=0.03)


def test_pacf_of_ar1_cuts_off_after_lag_one():
    p = pacf(ar1(0.6, 20000), 4)
    assert p[0] == 1.0 and p[1] == pytest.approx(0.6, abs=0.03)
    assert all(abs(v) < 0.04 for v in p[2:])
    r = acf([1, 2, 3, 4, 5], 2)
    assert pacf([1, 2, 3, 4, 5], 2)[2] == pytest.approx((r[2] - r[1] ** 2) / (1 - r[1] ** 2))


def test_ljung_box_hand_value_and_shapes():
    table = ljung_box([1, 2, 3, 4, 5], 1)
    assert table.columns == ("lag", "q_stat", "p_value")
    assert table["q_stat"][0] == pytest.approx(5 * 7 * 0.16 / 4)  # 1.4
    assert table["p_value"][0] == pytest.approx(chi2_sf(1.4, 1))
    assert list(ljung_box(white_noise(300), 5)["lag"]) == [1, 2, 3, 4, 5]
    assert list(ljung_box(white_noise(300), [3, 10])["lag"]) == [3, 10]


def test_volatility_clusters_but_returns_do_not_predict_themselves():
    rng = random.Random(5)
    s2, rets = 1e-4, []
    for _ in range(4000):  # GARCH(1,1) returns: no direction signal, strong vol clustering
        e = math.sqrt(s2) * rng.gauss(0, 1)
        rets.append(e)
        s2 = 2e-6 + 0.1 * e * e + 0.85 * s2
    raw = ljung_box(rets, 10)
    absolute = ljung_box([abs(v) for v in rets], 10)
    # heavy tails inflate the raw statistic a little, but nothing like the |r| statistic
    assert raw["p_value"][-1] > 1e-3
    assert absolute["p_value"][-1] < 1e-10
    assert ljung_box(white_noise(2000, 9), 10)["p_value"][-1] > 0.01


def test_acf_table_bands_and_columns():
    t = acf_table(white_noise(1000), 5)
    assert t.columns == ("lag", "acf", "lower", "upper", "q_stat", "p_value")
    assert list(t["lag"]) == [1, 2, 3, 4, 5]
    z = normal_ppf(0.975)
    assert t["upper"][0] == pytest.approx(z / math.sqrt(1000))
    assert t["lower"][0] == pytest.approx(-z / math.sqrt(1000))
    assert t["upper"][3] > t["upper"][0]  # Bartlett bands widen with lag
    assert all(
        a == pytest.approx(b) for a, b in zip(t["acf"], acf(white_noise(1000), 5)[1:], strict=True)
    )
    strong = acf_table(ar1(0.7, 1000), 3)
    assert strong["acf"][0] > strong["upper"][0]


@pytest.mark.parametrize(
    "call",
    [
        lambda: acf([1.0, 1.0, 1.0], 1),
        lambda: acf([1.0], 1),
        lambda: acf([1.0, 2.0, 3.0], 3),
        lambda: acf([1.0, 2.0, float("nan")], 1),
        lambda: acf([1.0, 2.0, None], 1),
        lambda: acf([1.0, 2.0, 3.0], -1),
        lambda: ljung_box([1.0, 2.0, 4.0, 3.0], 0),
        lambda: ljung_box([1.0, 2.0, 4.0, 3.0], []),
        lambda: ljung_box([1.0, 2.0, 4.0, 3.0], True),  # a bool is not a lag count
        lambda: acf([0.3 if i % 2 else 0.1 + 0.2 for i in range(20)], 2),  # constant up to an ulp
        lambda: ljung_box([1.0, 2.0, 4.0, 3.0, 5.0], 1, model_df=1),
        lambda: acf_table([1.0, 2.0, 4.0, 3.0], 2, alpha=1.5),
    ],
)
def test_acf_family_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------ percentile rank


def test_rolling_percentile_rank_hand_values_and_warmup():
    out = rolling_percentile_rank([3, 1, 2, 5, 4], 3)
    assert out[:2] == [None, None]
    assert out[2:] == pytest.approx([2 / 3, 1.0, 2 / 3])
    loose = rolling_percentile_rank([3, 1, 2, 5, 4], 3, min_periods=1)
    assert loose[0] == 1.0 and loose[1] == 0.5


def test_rolling_percentile_rank_is_causal_and_skips_none():
    base = white_noise(60, 3)
    a = rolling_percentile_rank(base, 20)
    changed = base[:40] + [v + 50 for v in base[40:]]
    b = rolling_percentile_rank(changed, 20)
    assert a[:40] == b[:40] and a[45:] != b[45:]
    with_none = rolling_percentile_rank([None, None, 1.0, 2.0, 3.0, None, 4.0], 3, min_periods=2)
    assert with_none == [None, None, None, 1.0, 1.0, None, 1.0]


def test_expanding_percentile_rank():
    out = expanding_percentile_rank([2, 4, 1, 3], min_periods=2)
    assert out == [None, 1.0, pytest.approx(1 / 3), pytest.approx(0.75)]
    assert expanding_percentile_rank([None, 5.0, 6.0], min_periods=1) == [None, 1.0, 1.0]


@pytest.mark.parametrize(
    "call",
    [
        lambda: rolling_percentile_rank([1.0, 2.0], 0),
        lambda: rolling_percentile_rank([1.0, 2.0], 3, min_periods=4),
        lambda: rolling_percentile_rank([1.0, 2.0], 2, min_periods=0),
        lambda: expanding_percentile_rank([1.0], min_periods=0),
        # NaN has no rank: it used to get rank 1.0 and then corrupt the window (IndexError)
        lambda: rolling_percentile_rank([0.3, 1.2, math.nan, 0.7, 2.0], 2),
        lambda: expanding_percentile_rank([0.3, math.nan, 0.7], min_periods=1),
    ],
)
def test_percentile_rank_rejects_bad_arguments(call):
    with pytest.raises(ValueError):
        call()
