"""Always-valid A/B inference: type-I error under continuous peeking, power, the textbook
minimum detectable effect, paired differences, CUPED, and the bot's ``ABTest`` end to end."""

from __future__ import annotations

import asyncio
import json
import math
import random
import statistics
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_bot import Memory, bot_config, manager, message, press, say, wait_until

from vietquant.bot import views
from vietquant.bot.core import Bot, _ab_options, _Usage
from vietquant.bot.sessions import ABTest, Session, SessionManager
from vietquant.stats.sequential import (
    cuped_adjust,
    cuped_predictable,
    mde_paired,
    msprt_gaussian,
    msprt_sign,
    msprt_t,
    paired_differences,
    power_paired,
    sample_size_paired,
    sequential_horizon,
    t_quantile,
    trimmed_mean,
    z_quantile,
)

ALPHA = 0.05


def rejection_rate(draw, runs: int, n: int, method, **kwargs: Any) -> float:
    hits = 0
    for _ in range(runs):
        path = method([draw() for _ in range(n)], **kwargs)
        hits += path.rejected_at is not None  # stopped at *some* peek
    return hits / runs


# -- type-I error under continuous peeking ------------------------------------------------------


def test_peeking_at_every_observation_keeps_type_one_error_below_alpha() -> None:
    rng = random.Random(20240601)
    gauss = rejection_rate(lambda: rng.gauss(0, 7.0), 1000, 80, msprt_t, alpha=ALPHA)
    assert gauss <= ALPHA
    # heavy tails (Student t with 3 d.f.) are conservative, not anti-conservative
    heavy = rejection_rate(
        lambda: rng.gauss(0, 1) / math.sqrt(rng.gammavariate(1.5, 2.0) / 3.0),
        1000,
        80,
        msprt_t,
        alpha=ALPHA,
    )
    assert heavy <= ALPHA
    # the known-variance version of Johari et al.
    known = rejection_rate(
        lambda: rng.gauss(0, 1), 1000, 80, msprt_gaussian, sigma=1.0, tau=0.5, alpha=ALPHA
    )
    assert known <= ALPHA
    # the sign test needs no shape at all, here Cauchy data
    cauchy = rejection_rate(
        lambda: math.tan(math.pi * (rng.random() - 0.5)), 1000, 80, msprt_sign, alpha=ALPHA
    )
    assert cauchy <= ALPHA


def test_the_naive_test_is_inflated_by_the_same_peeking() -> None:
    """The contrast that motivates the module: |t| > 1.96 checked after every pair."""
    rng = random.Random(7)
    runs = 600
    hits = 0
    for _ in range(runs):
        total = square = 0.0
        for n in range(1, 81):
            x = rng.gauss(0, 1)
            total += x
            square += x * x
            if n >= 5:
                mean = total / n
                sd = math.sqrt((square - n * mean * mean) / (n - 1))
                if abs(mean / (sd / math.sqrt(n))) > 1.96:
                    hits += 1
                    break
    assert hits / runs > 0.2


def test_confidence_sequence_covers_the_true_mean_at_all_times() -> None:
    rng = random.Random(11)
    runs, misses = 600, 0
    for _ in range(runs):
        path = msprt_t([rng.gauss(2.0, 3.0) for _ in range(80)], alpha=ALPHA)
        misses += any(lo > 2.0 or hi < 2.0 for lo, hi in zip(path.lower, path.upper, strict=True))
    assert misses / runs <= ALPHA


def test_closed_form_matches_numerical_integration_over_scale_and_effect() -> None:
    """Lambda_n of the unknown-variance mSPRT equals the integral of the likelihood ratio over
    sigma (right Haar prior) and the effect (normal prior), computed by quadrature."""
    x = [0.3, -0.2, 1.1, 0.5, 0.9]
    tau, n = 0.5, len(x)
    q, s1 = sum(v * v for v in x), sum(x)
    hi = 12 / math.sqrt(q / n)

    def simpson(f, upper: float, steps: int) -> float:
        h = upper / steps
        total = 0.0
        for i in range(steps + 1):
            weight = 1 if i in (0, steps) else (4 if i % 2 else 2)
            total += weight * f(i * h)
        return total * h / 3

    # integrate the effect over [-6 tau, 6 tau]
    def inner_shifted(s: float) -> float:
        lo = -6 * tau
        return s ** (n - 1) * simpson(
            lambda u: (
                math.exp(-0.5 * (s * s * q - 2 * s * (lo + u) * s1 + n * (lo + u) ** 2))
                * math.exp(-((lo + u) ** 2) / (2 * tau * tau))
                / (tau * math.sqrt(2 * math.pi))
            ),
            12 * tau,
            400,
        )

    numerator = simpson(inner_shifted, hi, 1500)
    denominator = simpson(lambda s: s ** (n - 1) * math.exp(-s * s * q / 2), hi, 1500)
    assert math.exp(msprt_t(x, tau=tau).log_lr[-1]) == pytest.approx(
        numerator / denominator, rel=1e-4
    )


def test_p_value_is_monotone_and_the_sequence_excludes_zero_exactly_when_p_is_small() -> None:
    rng = random.Random(3)
    path = msprt_t([rng.gauss(0.8, 1.0) for _ in range(60)], alpha=ALPHA)
    assert all(b <= a for a, b in zip(path.p_value, path.p_value[1:], strict=False))
    for p, lo, hi in zip(path.p_value, path.lower, path.upper, strict=True):
        assert (p <= ALPHA) == (lo > 0 or hi < 0)
    assert path.rejected_at is not None
    assert path.p_value[path.rejected_at - 1] <= ALPHA < path.p_value[path.rejected_at - 2]


# -- power -------------------------------------------------------------------------------------


def test_the_sequential_test_has_power_on_a_planted_effect() -> None:
    rng = random.Random(5)
    # effect of 0.6 sd, 60 pairs
    power = rejection_rate(lambda: rng.gauss(0.6, 1.0), 400, 60, msprt_t, alpha=ALPHA)
    assert power >= 0.85
    robust = rejection_rate(lambda: rng.gauss(0.6, 1.0), 400, 60, msprt_sign, alpha=ALPHA)
    assert robust >= 0.5


def test_sequential_horizon_forecasts_the_stopping_time() -> None:
    n = sequential_horizon(0.6, 1.0, alpha=ALPHA)
    assert n is not None and 10 < n < 60
    assert sequential_horizon(0.0, 1.0) is None


# -- fixed-horizon planning --------------------------------------------------------------------


def test_minimum_detectable_effect_matches_the_textbook_formula() -> None:
    z = z_quantile(0.975) + z_quantile(0.8)
    assert z == pytest.approx(2.8016, abs=1e-4)  # 1.96 + 0.8416
    assert mde_paired(100, 1.0) == pytest.approx(0.28016, abs=1e-4)
    assert mde_paired(25, 4.0) == pytest.approx(2.8016 * 4 / 5, abs=1e-3)
    # n = ((z_a + z_b) sd / delta)^2: the same formula solved for n
    assert sample_size_paired(0.5, 1.0, exact=False) == math.ceil((2.8016 / 0.5) ** 2) == 32
    # the exact t-test needs a few more pairs; the one-sample t-test table value for d = 0.5
    assert sample_size_paired(0.5, 1.0) == 34
    assert mde_paired(12, 1.0, exact=True) > mde_paired(12, 1.0)
    assert t_quantile(0.975, 10) == pytest.approx(2.2281, abs=1e-3)


def test_exact_power_agrees_with_simulation_and_the_normal_limit() -> None:
    rng = random.Random(13)
    n, delta, runs = 12, 0.7, 6000
    crit = t_quantile(0.975, n - 1)
    wins = 0
    for _ in range(runs):
        x = [rng.gauss(delta, 1.0) for _ in range(n)]
        t = statistics.mean(x) / (statistics.stdev(x) / math.sqrt(n))
        wins += abs(t) > crit
    assert power_paired(n, delta, 1.0) == pytest.approx(wins / runs, abs=0.015)
    assert power_paired(5000, 0.0, 1.0) == pytest.approx(ALPHA, abs=1e-3)
    assert power_paired(34, 0.5, 1.0) >= 0.8 > power_paired(33, 0.5, 1.0)


# -- paired blocks -----------------------------------------------------------------------------


def test_paired_difference_pairs_adjacent_blocks_and_ignores_a_trailing_one() -> None:
    assert paired_differences([3, 1, 2, 5, 9], [0, 1, 1, 0, 0]) == [2, 3]
    with pytest.raises(ValueError, match="one block of each arm"):
        paired_differences([1, 2], [0, 0])


def test_paired_difference_is_unbiased_under_drift_and_a_fixed_order_is_not() -> None:
    effect, drift = 1.5, 2.0
    random_means, fixed_means = [], []
    for seed in range(300):
        schedule = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 40, seed=seed).schedule
        values = [drift * i + (effect if arm == 0 else 0.0) for i, arm in enumerate(schedule)]
        random_means.append(statistics.mean(paired_differences(values, schedule)))
        fixed = [0, 1] * 20  # A always first
        values = [drift * i + (effect if arm == 0 else 0.0) for i, arm in enumerate(fixed)]
        fixed_means.append(statistics.mean(paired_differences(values, fixed)))
    assert statistics.mean(random_means) == pytest.approx(effect, abs=0.1)
    assert statistics.mean(fixed_means) == pytest.approx(effect - drift)  # biased by the drift


# -- CUPED -------------------------------------------------------------------------------------


def test_cuped_lowers_the_variance_by_one_minus_rho_squared() -> None:
    rng = random.Random(17)
    x = [rng.gauss(0, 1) for _ in range(4000)]
    y = [1.0 + 0.9 * xi + rng.gauss(0, 0.5) for xi in x]  # rho^2 = 0.81 / (0.81 + 0.25)
    fit = cuped_adjust(y, x)
    rho2 = 0.81 / 1.06
    assert fit.theta == pytest.approx(0.9, abs=0.05)
    assert fit.variance_ratio == pytest.approx(1 - rho2, abs=0.03)
    assert statistics.mean(fit.adjusted) == pytest.approx(statistics.mean(y))
    uncorrelated = cuped_adjust(y, [rng.gauss(0, 1) for _ in y])
    assert uncorrelated.variance_ratio > 0.99


def test_sequential_cuped_cuts_variance_and_keeps_the_type_one_error() -> None:
    rng = random.Random(19)

    hits = 0
    ratios = []
    for _ in range(600):
        z = [rng.gauss(0, 1) for _ in range(60)]
        d = [1.2 * zi + rng.gauss(0, 0.6) for zi in z]
        fit = cuped_predictable(d, z)
        ratios.append(fit.variance_ratio)
        hits += msprt_t(fit.adjusted, alpha=ALPHA).rejected_at is not None
    assert statistics.mean(ratios) < 0.5
    assert hits / 600 <= ALPHA


# -- ABTest on a fake session ------------------------------------------------------------------


class FakeStrategy:
    TUNABLE = ("half_spread_bps",)

    def __init__(self) -> None:
        self.id = "xv"
        self.instrument = "HL:BTC"
        self.value = D(3)
        self.max_position = D("0.05")

    def params(self) -> dict[str, Any]:
        return {"half_spread_bps": self.value}

    def set_param(self, name: str, value: D) -> D:
        self.value = value
        return value


class FakeMonitor:
    def __init__(self) -> None:
        self.equity = D(1000)
        self.fills = 0
        self.turnover = D(0)
        self.fees = D(0)
        self.markout = 0.0
        self.mid = D(50_000)
        self.limits: dict[str, D] = {}
        self.rt = SimpleNamespace(
            accounting=SimpleNamespace(equity=None),
            cache=SimpleNamespace(mid=lambda instrument: self.mid),
        )
        self._sync()

    def _sync(self) -> None:
        self.rt.accounting.equity = self.equity

    def pnl(self) -> dict[str, int]:
        return {"fills": self.fills}

    def markout_value(self, horizon_s: int = 10) -> float:
        return self.markout


class Harness:
    """A session manager over a fake node whose P&L is driven by the parameter value."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, seed: int = 1) -> None:
        monkeypatch.setattr(SessionManager, "_ensure_ticker", lambda self: None)
        self.events: list[str] = []
        config = bot_config(tmp_path)
        self.manager = SessionManager(config, notify=lambda kind, s, f: self.events.append(kind))
        self.strategy = FakeStrategy()
        self.monitor = FakeMonitor()
        node = SimpleNamespace(
            runtime=SimpleNamespace(
                strategies=[self.strategy],
                risk=SimpleNamespace(config=SimpleNamespace(max_position_by_instrument={})),
            )
        )
        self.session: Session = self.manager.sessions["t"]
        self.session.state, self.session.node, self.session.monitor = "running", node, self.monitor
        self.rng = random.Random(seed)
        self.now = 0
        self.tmp_path = tmp_path

    def run(self, *, effect_per_s: float, noise: float, max_s: int = 100_000) -> None:
        """Advance one second at a time; parameter value 4 earns ``effect_per_s`` more than 2."""
        test = self.session.ab
        self.now = test.block_started_ns
        for _ in range(max_s):
            if self.session.ab is None:
                return
            self.now += 1_000_000_000
            gain = effect_per_s if self.strategy.value == D(4) else 0.0
            step = gain + self.rng.gauss(0, noise)
            self.monitor.equity += D(str(round(step, 6)))
            self.monitor.fills += 1
            self.monitor.turnover += D(100)
            self.monitor.fees += D("0.01")
            self.monitor.markout += step * 0.5
            self.monitor.mid *= D(str(round(1 + self.rng.gauss(0, 1e-5), 8)))
            self.monitor._sync()
            self.manager._step_ab(self.session, self.now)
        raise AssertionError("the test never finished")


def start(h: Harness, **kwargs: Any) -> ABTest:
    return h.manager.start_ab(
        "t",
        "half_spread_bps",
        D(2),
        D(4),
        block_min=1.0,
        blocks=kwargs.pop("blocks", 40),
        washout_s=10.0,
        seed=kwargs.pop("seed", 5),
        **kwargs,
    )


def test_ab_stops_early_on_a_planted_effect_and_records_a_study_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = Harness(tmp_path, monkeypatch)
    test = start(h, auto_stop=True)
    h.run(effect_per_s=0.5, noise=2.0)
    assert test.ended == "auto_stop" and test.stop_reason == "excludes_zero"
    assert len(test.results) < 40 and len(test.results) % 2 == 0
    s = test.summary()
    assert s["decision"]["winner"] == "B"  # B (value 4) earns more, so A - B < 0
    assert s["sequential"]["upper"] < 0 < 1 and s["sequential"]["p"] <= ALPHA
    assert s["sequential"]["estimate"] < 0
    assert "ab_finished" in h.events
    assert h.strategy.value == D(3)  # restored
    # recorded: JSONL ledger and a trial of the session's study
    line = json.loads((tmp_path / "state" / "ab_tests.jsonl").read_text().splitlines()[-1])
    assert line["ended"] == "auto_stop" and line["pairs"] == s["pairs"]
    assert line["sequential"]["p"] == pytest.approx(s["sequential"]["p"])
    assert test.recorded["study"] == "bot-ab-t" and test.recorded["trial"] == 1
    from vietquant.research.study import Study

    study = Study.open("bot-ab-t", path=tmp_path / "state" / "experiments.db", create=False)
    trial = study.trials()[0]
    assert trial.source == "bot-ab" and trial.n_obs == s["pairs"]
    assert trial.config["param"] == "half_spread_bps"
    # the view shows the verdict, the sequence and the forecast, in both languages
    for lang in ("vi", "en"):
        text = views.ab_view(test, views.UI(lang))
        assert "<blockquote expandable>" in text and "✅" in text and "bot-ab-t" in text


def test_ab_without_effect_runs_to_the_end_and_selection_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = Harness(tmp_path, monkeypatch, seed=2)
    for round_ in (1, 2):
        test = start(h, blocks=16, seed=round_)
        h.run(effect_per_s=0.0, noise=2.0)
        s = test.summary()
        assert test.ended == "completed" and len(test.results) == 16
        assert s["decision"]["winner"] is None and not s["sequential"]["significant"]
        assert s["sequential"]["lower"] < 0 < s["sequential"]["upper"]
        assert s["pairs"] == 8 and s["power"]["mde"] > 0
        assert test.recorded["trial"] == round_  # every test counts toward the deflation
    assert test.recorded["study_trials"] == 2
    text = views.ab_view(test, views.UI("en"))
    assert "⏳" in text and "MDE" in text


def test_ab_markout_outcome_is_per_notional_bps_and_drops_unfilled_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 4, seed=1, outcome="markout")
    rows = [
        # arm, markout usd, fees, turnover
        (0, 3.0, 1.0, 1000.0),  # (3 - 1) / 1000 = 20 bps
        (1, 1.0, 0.5, 500.0),  # 10 bps
        (0, 2.0, 0.0, 0.0),  # no turnover: undefined
        (1, 5.0, 0.0, 100.0),
    ]
    for arm, usd, fees, turnover in rows:
        test.results.append(
            {
                "arm": arm,
                "pnl": 0.0,
                "fills": 1,
                "turnover": turnover,
                "markout_usd": usd,
                "fees": fees,
            }
        )
    s = test.summary()
    assert s["pairs"] == 1 and s["pairs_dropped"] == 1
    assert s["paired"]["mean"] == pytest.approx(10.0)
    assert s["A"]["markout_bps"] == pytest.approx((2.0 + 2.0) / 1000 * 1e4)
    text = views.ab_view(test, views.UI("en"))
    assert "bps of turnover" in text and "dropped" in text


def test_ab_median_statistic_uses_the_sign_test_and_robust_summary_is_reported() -> None:
    test = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 40, seed=3, statistic="median")
    rng = random.Random(4)
    for arm in test.schedule:
        gain = 3.0 if arm == 0 else 0.0
        # a heavy outlier every few blocks would wreck a mean-based test
        noise = 400.0 if rng.random() < 0.1 else rng.gauss(0, 1)
        test.results.append({"arm": arm, "pnl": gain + noise, "fills": 1, "turnover": 100.0})
    s = test.summary()
    assert s["sequential"]["method"] == "msprt_sign"
    assert s["sequential"]["estimate"] > 1.0
    assert s["robust"]["median"] > 1.0
    # the trimmed mean sits nearer the planted gain of 3 than the outlier-driven mean
    assert abs(s["robust"]["trimmed"] - 3.0) < abs(s["paired"]["mean"] - 3.0)
    assert s["robust"]["sign_p"] < 0.05


def test_ab_type_one_error_holds_under_drift_skewed_noise_and_random_order() -> None:
    """Both arms are identical; blocks drift and carry skewed noise.  Randomising the order
    inside each pair makes the differences symmetric, so the stop rule, read after every
    pair, rejects no more often than alpha."""
    rng = random.Random(31)
    runs, hits_t, hits_sign = 400, 0, 0
    for run in range(runs):
        test = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 60, seed=run + 1000)
        for i, arm in enumerate(test.schedule):
            pnl = 0.8 * i + 5.0 * rng.expovariate(1.0)
            test.results.append({"arm": arm, "pnl": pnl, "fills": 1, "turnover": 1.0})
        analysis = test.analyse(plan=False)
        hits_t += analysis["path"].rejected_at is not None
        hits_sign += analysis["sign"].rejected_at is not None
    assert hits_t / runs <= ALPHA
    assert hits_sign / runs <= ALPHA


def test_ab_futility_needs_a_target_and_a_sequence_inside_it() -> None:
    test = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 400, seed=3, target=5.0)
    rng = random.Random(8)
    for arm in test.schedule[:300]:
        test.results.append({"arm": arm, "pnl": rng.gauss(0, 1), "fills": 1, "turnover": 1.0})
    decision = test.analyse()["decision"]
    assert decision == {"stop": True, "reason": "futility", "winner": None}
    plain = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 400, seed=3)
    plain.results = list(test.results)
    assert plain.analyse()["decision"]["stop"] is False


def test_ab_cuped_uses_the_previous_block_volatility() -> None:
    test = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 80, seed=9, cuped=True)
    rng = random.Random(10)
    vol_prev = 1.0
    for arm in test.schedule:
        vol = rng.uniform(0.5, 2.0)
        test.results.append(
            {
                "arm": arm,
                "pnl": 3.0 * vol_prev + rng.gauss(0, 0.3),
                "fills": 1,
                "turnover": 1.0,
                "vol": vol,
            }
        )
        vol_prev = vol
    s = test.summary()
    assert s["cuped"] is not None and s["cuped"]["variance_ratio"] < 0.7


def test_ab_view_renders_a_test_with_no_or_one_pair() -> None:
    test = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 12, seed=1)
    assert "A/B" in views.ab_view(test, views.UI("vi"))
    for arm, pnl in zip(test.schedule[:3], (1.0, 2.0, 3.0), strict=True):
        test.results.append({"arm": arm, "pnl": pnl, "fills": 1, "turnover": 1.0})
    s = test.summary()
    assert s["pairs"] == 1 and not s["decision"]["stop"]
    assert math.isnan(s["power"]["mde"])
    assert "A/B" in views.ab_view(test, views.UI("en"))


def test_trimmed_mean_and_invalid_designs() -> None:
    assert trimmed_mean([1, 2, 3, 4, 100], 0.2) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 4, seed=1, outcome="sharpe")
    with pytest.raises(ValueError):
        ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 4, seed=1, alpha=1.5)


# -- /ab option parsing ------------------------------------------------------------------------


def test_ab_options_parse_a_strict_allow_list() -> None:
    args = ["half_spread_bps", "2", "4", "outcome=markout", "10", "stat=MEDIAN", "auto=on"]
    options = _ab_options(args)
    assert args == ["half_spread_bps", "2", "4", "10"]  # positionals kept in order
    assert options == {"outcome": "markout", "statistic": "median", "auto_stop": True}
    assert _ab_options(["p", "1", "2"]) == {}
    full = _ab_options(["alpha=0.01", "effect=0.5", "cuped=off"])
    assert full == {"alpha": 0.01, "effect": 0.5, "cuped": False}


@pytest.mark.parametrize(
    "token",
    [
        "bogus=1",  # unknown key
        "outcome=sharpe",
        "auto=yes",
        "alpha=0.9",
        "alpha=0",
        "effect=-1",
        "effect=1e30",  # absurd magnitude
        "effect=" + "9" * 5000,  # oversized value
        "effect=",
        "stat=" + "a" * 5000,
        "=1",
    ],
)
def test_ab_options_refuse_bad_tokens(token: str) -> None:
    with pytest.raises(_Usage):
        _ab_options(["p", "1", "2", token])


def test_ab_options_refuse_duplicates() -> None:
    with pytest.raises(_Usage):
        _ab_options(["p", "1", "2", "auto=on", "auto=off"])


def test_ab_command_confirms_the_design_and_refuses_bad_options(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/run t 2"), settle=0.5)
        session = bot.sessions.get("t")
        await wait_until(lambda: session.monitor.pnl()["fills"] >= 1)

        bad = [
            "/ab half_spread_bps 2 4 bogus=1",
            "/ab half_spread_bps 2 4 auto=on auto=off",
            "/ab half_spread_bps 2 4 effect=" + "9" * 4000,
            "/ab half_spread_bps 2 4 outcome=sharpe",
        ]
        for text in bad:
            before = len(memory.out)
            await say(bot, message(text))
            assert "/ab" in memory.last() and session.ab is None  # the usage line, nothing started
            assert not any(
                o["op"] == "send" and o["buttons"] and o["buttons"][0][0][1].startswith("y:")
                for o in memory.out[before:]
            )

        await say(
            bot,
            message("/ab half_spread_bps 2 4 1 4 outcome=markout stat=median auto=on effect=0.5"),
        )
        assert "markout" in memory.last() and "auto-stop" in memory.last()
        assert session.ab is None  # asks first
        await say(bot, press(memory.nonce()), settle=0.2)
        test = session.ab
        assert test is not None
        assert (test.outcome, test.statistic, test.auto_stop, test.target) == (
            "markout",
            "median",
            True,
            0.5,
        )
        await say(bot, message("/ab status"))
        assert "A/B" in memory.last() and "<blockquote expandable>" in memory.last()
        await say(bot, message("/ab stop"))
        assert session.ab is None and session.last_ab is test
        await say(bot, message("/stop t"))
        await wait_until(lambda: not session.running)
        await bot.stop()

    asyncio.run(scenario())
