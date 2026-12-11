"""Multiple-testing haircuts: Harvey-Liu-Zhu Table 4, the t-statistic hurdle, the decay prior."""

from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant import analytics as va

NORM = statistics.NormalDist()

# Harvey, Liu & Zhu (2016), Table 4: ten tests, p-values in percent as printed, alpha = 5%.
HLZ_P = [4.66, 0.85, 2.71, 0.05, 3.00, 0.84, 0.00, 0.00, 0.60, 1.28]
HLZ_T = [1.99, 2.63, 2.21, 3.43, 2.17, 2.64, 4.56, 5.34, 2.75, 2.49]


def discovered(flags: list[bool]) -> set[int]:
    return {i + 1 for i, f in enumerate(flags) if f}


def test_harvey_liu_zhu_table_4_discoveries() -> None:
    p = [x / 100 for x in HLZ_P]
    # the printed p-values are the two-sided normal p-values of the printed (rounded) t-statistics
    for t, pct in zip(HLZ_T, HLZ_P, strict=True):
        assert 200 * NORM.cdf(-t) == pytest.approx(pct, abs=0.02)
    assert all(x <= 0.05 for x in p)  # every test passes the single-test 5% hurdle: 10 of 10
    # Example 4.4.1-4.4.3: Bonferroni finds tests 4, 7, 8; Holm adds 9; BHY adds 6 and 2
    assert discovered(va.multiple_testing_discoveries(p, 0.05, "bonferroni")) == {4, 7, 8}
    assert discovered(va.multiple_testing_discoveries(p, 0.05, "holm")) == {4, 7, 8, 9}
    assert discovered(va.multiple_testing_discoveries(p, 0.05, "bhy")) == {2, 4, 6, 7, 8, 9}


def test_adjusted_p_values_follow_the_definitions() -> None:
    p = [x / 100 for x in HLZ_P]
    c = sum(1 / j for j in range(1, 11))
    assert c == pytest.approx(2.929, abs=1e-3)
    bonf = va.adjust_p_values(p, "bonferroni")
    assert bonf == [min(1.0, 10 * x) for x in p]
    holm = va.adjust_p_values(p, "holm")
    order = sorted(range(10), key=p.__getitem__)
    running = 0.0
    for b, i in enumerate(order, start=1):
        running = max(running, min(1.0, (10 - b + 1) * p[i]))
        assert holm[i] == pytest.approx(running)
    bhy = va.adjust_p_values(p, "bhy")
    for b, i in enumerate(order, start=1):
        assert bhy[i] <= min(1.0, 10 * c * p[i] / b) + 1e-15
    # tests 6 and 2 (ranks 5, 6) fail Holm at 5%: 6 * 0.84% = 5.04%, carried to test 2 by the max
    assert holm[5] == pytest.approx(0.0504) and holm[1] == pytest.approx(0.0504)
    assert all(h <= b + 1e-15 for h, b in zip(holm, bonf, strict=True))  # Holm never stricter
    assert max(bhy[i] for i in (1, 3, 5, 6, 7, 8)) <= 0.05 < min(bhy[i] for i in (0, 2, 4, 9))


@pytest.mark.parametrize("seed", range(4))
def test_adjustments_agree_with_the_papers_sequential_rules(seed: int) -> None:
    rng = random.Random(seed)
    m = 40
    p = [rng.random() ** 3 for _ in range(m)]  # many small p-values
    alpha = 0.05
    order = sorted(range(m), key=p.__getitem__)
    # Holm step-down: reject while p_(b) <= alpha / (M + 1 - b)
    holm = set()
    for b, i in enumerate(order, start=1):
        if p[i] > alpha / (m + 1 - b):
            break
        holm.add(i)
    # BHY step-up: reject every test up to the largest b with p_(b) <= b alpha / (M c(M))
    c = sum(1 / j for j in range(1, m + 1))
    k = max((b for b, i in enumerate(order, start=1) if p[i] <= b * alpha / (m * c)), default=0)
    bhy = {order[b] for b in range(k)}
    for method, expected in (("holm", holm), ("bhy", bhy)):
        got = va.multiple_testing_discoveries(p, alpha, method)
        assert {i for i, f in enumerate(got) if f} == expected
    nested = [
        {i for i, f in enumerate(va.multiple_testing_discoveries(p, alpha, mt)) if f}
        for mt in ("bonferroni", "holm", "bhy")
    ]
    assert nested[0] <= nested[1]  # Holm is uniformly more powerful than Bonferroni


def test_t_stat_hurdle_matches_the_published_bonferroni_value() -> None:
    # HLZ: the Bonferroni benchmark t-statistic rises from 1.96 (one test) to 3.78 with the 316
    # factors published by 2012
    assert va.t_stat_hurdle(1) == pytest.approx(1.96, abs=0.001)
    assert va.t_stat_hurdle(316, method="bonferroni") == pytest.approx(3.78, abs=0.005)
    assert va.t_stat_hurdle(316, method="bonferroni") == pytest.approx(
        NORM.inv_cdf(1 - 0.05 / 316 / 2), rel=1e-12
    )
    # the best of the tests faces the same hurdle under Holm, a stricter one under BHY, and a
    # lower rank-dependent one for the others
    assert va.t_stat_hurdle(316, method="holm") == va.t_stat_hurdle(316, method="bonferroni")
    assert va.t_stat_hurdle(316, method="bhy") > va.t_stat_hurdle(316, method="bonferroni")
    ranks = [va.t_stat_hurdle(316, method="bhy", rank=r) for r in (1, 10, 100, 316)]
    assert ranks == sorted(ranks, reverse=True)
    assert va.t_stat_hurdle(316, method="holm", rank=316) == pytest.approx(1.96, abs=0.001)
    assert va.t_stat_hurdle(100, alpha=0.01) > va.t_stat_hurdle(100, alpha=0.05)
    # a t-statistic exactly at its hurdle has an adjusted p-value at alpha
    hurdle = va.t_stat_hurdle(50, method="bonferroni")
    assert va.haircut_t_stat(hurdle, 50, method="bonferroni")["adjusted_p_value"] == pytest.approx(
        0.05
    )


def test_haircut_t_stat_and_haircut_sharpe_share_one_adjustment() -> None:
    for method in va.HAIRCUT_METHODS:
        h = va.haircut_t_stat(3.4, 80, method=method, rank=2)
        factor = {"bonferroni": 80, "holm": 79, "bhy": 80 * sum(1 / j for j in range(1, 81)) / 2}
        p = 2 * NORM.cdf(-3.4)
        adj = min(1.0, p * factor[method])
        assert h["adjusted_p_value"] == pytest.approx(adj, rel=1e-12)
        assert h["adjusted_t_stat"] == pytest.approx(NORM.inv_cdf(1 - adj / 2), rel=1e-12)
        assert h["haircut"] == pytest.approx(1 - h["adjusted_t_stat"] / 3.4, rel=1e-12)
        s = va.haircut_sharpe(3.4 / math.sqrt(250), 250, 80, method=method, rank=2)
        assert s["adjusted_sharpe"] * math.sqrt(250) == pytest.approx(
            h["adjusted_t_stat"], rel=1e-12
        )
        assert s["haircut"] == pytest.approx(h["haircut"], rel=1e-12)
    wiped = va.haircut_t_stat(2.0, 100)
    assert wiped["adjusted_p_value"] == 1.0 and wiped["adjusted_t_stat"] == 0.0
    assert wiped["haircut"] == 1.0
    assert va.haircut_t_stat(-2.0, 5)["adjusted_t_stat"] is None
    assert va.haircut_t_stat(3.0, 1, method="holm")["haircut"] == pytest.approx(0.0, abs=1e-12)


def test_the_decay_prior_is_the_documented_mclean_pontiff_shrinkage() -> None:
    assert va.MCLEAN_PONTIFF_DECAY == {"out_of_sample": 0.26, "post_publication": 0.58}
    assert va.post_publication_decay(1.0) == pytest.approx(0.42)
    assert va.post_publication_decay(0.8, "out_of_sample") == pytest.approx(0.592)
    assert va.post_publication_decay(-0.5) == pytest.approx(-0.21)  # a sign is kept
    assert va.post_publication_decay(1.2, decay=0.0) == 1.2
    assert va.post_publication_decay(1.2, "out_of_sample", decay=0.5) == pytest.approx(0.6)
    with pytest.raises(ValueError, match="stage"):
        va.post_publication_decay(1.0, "pre_publication")
    with pytest.raises(ValueError, match="decay"):
        va.post_publication_decay(1.0, decay=1.5)


def test_multiple_testing_input_is_validated() -> None:
    with pytest.raises(ValueError, match="method"):
        va.adjust_p_values([0.01], "sidak")
    with pytest.raises(ValueError, match="p-values"):
        va.adjust_p_values([0.01, 1.2])
    with pytest.raises(ValueError):
        va.multiple_testing_discoveries([0.01], alpha=0.0)
    with pytest.raises(ValueError):
        va.t_stat_hurdle(0)
    with pytest.raises(ValueError):
        va.t_stat_hurdle(5, rank=6)
    with pytest.raises(ValueError):
        va.t_stat_hurdle(5, alpha=1.0)
    with pytest.raises(ValueError):
        va.haircut_t_stat(2.0, 5, rank=0)
    assert va.adjust_p_values([]) == []
