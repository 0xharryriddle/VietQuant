"""The lessons for stages 0, 1, 2, 4 and 6 of the staged path: they load, their exercises are
seeded, and every answer key agrees with a computation that does not use the key's oracle."""

from __future__ import annotations

import math
import re
import statistics
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from vietquant.learn import LANGS, exercise, exercises_for, get_lesson, grade, list_lessons
from vietquant.training import tasks, verify

STAGE_LESSONS = {
    "math_foundations": 11,
    "time_series": 12,
    "stochastic_calculus": 13,
    "microstructure": 14,
    "market_making": 15,
    "optimal_execution": 16,
    "hft_engineering": 17,
    "ab_vs_simulation": 18,
}
NEW_GENERATORS = [
    "mc_standard_error",
    "cholesky_entry",
    "pca_first_share",
    "sample_acf_lag",
    "arma11_acf",
    "garch_next_vol",
    "garch_half_life",
    "gbm_fit_drift",
    "gbm_prob_above",
    "gbm_interval_upper",
    "roll_spread_est",
    "ofi_event",
    "maker_markout",
    "maker_net_edge",
    "as_quotes",
    "glft_half_spread",
    "glft_skewed_quote",
    "sqrt_impact_cost",
    "feed_latency_quantile",
    "queue_backlog",
    "notional_ticks_lots",
    "ab_welch_t",
    "ab_blocks_needed",
    "concept_strict_loose",
    "concept_timestamp",
    "concept_ab_vs_sim",
]
# generators that were in the bank but taught by no lesson before these lessons
REUSED = [
    "kelly_discrete",
    "kelly_leverage",
    "parametric_var_vnd",
    "almgren_chriss_first",
    "weighted_mid",
]
# Jeff Yan thread ids the research notes record as read (threadreaderapp mirror)
READ_THREADS = {
    "1630593056612446208",  # Feb 28, fair price and maker rebates
    "1634021048961363969",  # Mar 10, making versus taking
    "1636350311974715393",  # Mar 16, viscous fluid
    "1637986806749872128",  # Mar 21, starting out
    "1639081513630461952",  # Mar 24, own pnl as a signal
    "1640008280457248768",  # Mar 26, manipulation
    "1645071419724926976",  # Apr 9, Python HFT
    "1649770610711580672",  # Apr 22, latency
    "1650868903114067968",  # Apr 25, mega-thread
    "1652778366125129729",  # Apr 30, units
    "1658249121520832512",  # May 15, A/B versus simulation
    "1674922352860094465",  # Jun 30, practical market making
}
LESSON_DIR = Path(__file__).resolve().parent.parent / "src" / "vietquant" / "learn" / "lessons"
SEEDS = range(6)


def inputs(name: str, seed: int) -> dict:
    return tasks.generate(name, seed=seed, lang="en").meta["inputs"]


def key(name: str, seed: int):
    return tasks.generate(name, seed=seed, lang="en").answer


# ------------------------------------------------------------------------------- lessons


@pytest.mark.parametrize("lang", LANGS)
def test_the_stage_lessons_load_in_order_after_the_first_ten(lang):
    lessons = {x.id: x for x in list_lessons(lang)}
    assert len(lessons) == 18
    for lesson_id, number in STAGE_LESSONS.items():
        lesson = lessons[lesson_id]
        assert lesson.number == number
        assert get_lesson(number, lang) is not None and get_lesson(lesson_id, lang).number == number
        assert len(lesson.exercises) >= 2 and lesson.title and lesson.summary


def test_every_new_generator_is_taught_by_a_stage_lesson_and_the_unused_ones_are_reused():
    taught = {t for lesson_id in STAGE_LESSONS for t in get_lesson(lesson_id, "en").exercises}
    assert set(NEW_GENERATORS) <= taught
    assert set(REUSED) <= taught
    assert taught <= {g.name for g in tasks.list_generators()}
    assert set(NEW_GENERATORS).isdisjoint(REUSED)


@pytest.mark.parametrize("lang", LANGS)
def test_stage_6_quotes_the_threads_it_is_about(lang):
    latency = get_lesson("hft_engineering", lang).body
    for thread in (
        "1645071419724926976",
        "1649770610711580672",
        "1652778366125129729",
        "1674922352860094465",
    ):
        assert f"https://threadreaderapp.com/thread/{thread}.html" in latency
    assert "matching engine time" in latency and "'strict' problems" in latency
    ab = get_lesson("ab_vs_simulation", lang).body
    assert "https://threadreaderapp.com/thread/1658249121520832512.html" in ab
    assert (
        "if you can simulate it, do that" in ab
        and "you can't simulate your market impact well" in ab
    )


def test_every_thread_a_lesson_cites_is_one_the_notes_record_as_read():
    cited = set()
    for path in sorted(LESSON_DIR.glob("*/*.md")):
        cited.update(
            re.findall(r"threadreaderapp\.com/thread/(\d+)\.html", path.read_text("utf-8"))
        )
    assert cited and cited <= READ_THREADS


# ----------------------------------------------------------------------------- exercises


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("lesson_id", STAGE_LESSONS)
def test_exercises_are_seeded_per_student_and_the_solution_grades_correct(
    lesson_id, lang, tmp_path
):
    first = exercises_for(lesson_id, "ann", lang)
    assert first == exercises_for(lesson_id, "ann", lang)
    other = exercises_for(lesson_id, "bao", lang)
    assert [e.seed for e in first] != [e.seed for e in other]
    assert all(a.prompt != b.prompt for a, b in zip(first, other, strict=True))
    for ex in first:
        final = re.findall(r"^(?:Final answer|Đáp án):\s*(.+)$", ex.solution, re.M)[-1]
        verdict = grade(lesson_id, ex.number, "ann", final, lang=lang, directory=tmp_path)
        assert verdict.correct and verdict.solution == ex.solution, (lesson_id, ex.task)


@pytest.mark.parametrize("name", NEW_GENERATORS)
def test_each_new_generator_is_deterministic_and_shares_numbers_across_languages(name):
    for seed in SEEDS:
        vi, en = (tasks.generate(name, seed=seed, lang=lang) for lang in ("vi", "en"))
        assert vi.group == en.group and vi.meta["inputs"] == en.meta["inputs"]
        assert vi.to_dict() == tasks.generate(name, seed=seed, lang="vi").to_dict()
        assert vi.prompt != en.prompt
    assert len({tasks.generate(name, seed=s, lang="en").group for s in range(12)}) > 6


@pytest.mark.parametrize("name", NEW_GENERATORS)
def test_a_wrong_answer_is_not_accepted(name):
    for seed in SEEDS:
        ex = tasks.generate(name, seed=seed, lang="en")
        if ex.answer.type == "number":
            wrong = f"Final answer: {ex.answer.value * 1.3 + 1.0}"
        elif ex.answer.type == "json":
            wrong = 'Final answer: {"bid": 1, "ask": 2}'
        else:
            wrong = f"Final answer: {'A' if ex.answer.value != 'A' else 'B'}"
        assert verify.score(ex.answer, wrong) < 1.0


# ---------------------------------------------------- keys against independent computations


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_mc_paths_needed_is_the_smallest_n_with_the_stated_standard_error():
    for seed in SEEDS:
        i = inputs("mc_standard_error", seed)
        n = key("mc_standard_error", seed).value
        assert i["std"] / math.sqrt(n) <= i["target_se"] + 1e-12
        assert i["std"] / math.sqrt(n - 1) > i["target_se"]


def test_cholesky_entry_and_pca_share_match_the_two_by_two_closed_forms():
    for seed in SEEDS:
        (a, c), (_, b) = inputs("cholesky_entry", seed)["cov"]
        assert key("cholesky_entry", seed).value == pytest.approx(math.sqrt(b - c * c / a))
        (a, c), (_, b) = inputs("pca_first_share", seed)["cov"]
        top = (a + b) / 2 + math.sqrt(((a - b) / 2) ** 2 + c * c)
        assert key("pca_first_share", seed).value == pytest.approx(top / (a + b))


def test_sample_acf_lag_matches_the_definition():
    for seed in SEEDS:
        x = inputs("sample_acf_lag", seed)["x"]
        mean = sum(x) / len(x)
        rho = sum((x[t] - mean) * (x[t - 1] - mean) for t in range(1, len(x))) / sum(
            (v - mean) ** 2 for v in x
        )
        assert key("sample_acf_lag", seed).value == pytest.approx(rho)


def test_arma11_acf_matches_the_textbook_recursion():
    for seed in SEEDS:
        i = inputs("arma11_acf", seed)
        phi_, theta = i["phi"], i["theta"]
        rho = (1 + phi_ * theta) * (phi_ + theta) / (1 + 2 * phi_ * theta + theta**2)
        want = rho * phi_ ** (i["lag"] - 1)
        assert key("arma11_acf", seed).value == pytest.approx(want)


def test_garch_keys_match_a_hand_recursion_and_the_half_life_formula():
    for seed in SEEDS:
        i = inputs("garch_next_vol", seed)
        var = i["omega"] / (1 - i["alpha"] - i["beta"])
        for r in i["returns"]:
            var = i["omega"] + i["alpha"] * r * r + i["beta"] * var
        assert key("garch_next_vol", seed).value == pytest.approx(math.sqrt(var))
        h = inputs("garch_half_life", seed)
        want = math.log(0.5) / math.log(h["alpha"] + h["beta"])
        assert key("garch_half_life", seed).value == pytest.approx(want)
        assert (h["alpha"] + h["beta"]) ** want == pytest.approx(0.5)


def test_gbm_keys_match_ito_closed_forms():
    for seed in SEEDS:
        p = inputs("gbm_fit_drift", seed)["prices"]
        logs = [math.log(b / a) for a, b in zip(p, p[1:], strict=False)]
        var = statistics.pvariance(logs) * 252
        assert key("gbm_fit_drift", seed).value == pytest.approx(
            statistics.fmean(logs) * 252 + var / 2
        )
        i = inputs("gbm_prob_above", seed)
        s, mu, sg, t = i["s0"], i["mu"], i["sigma"], i["horizon"]
        z = (math.log(s / i["level"]) + (mu - sg * sg / 2) * t) / (sg * math.sqrt(t))
        assert key("gbm_prob_above", seed).value == pytest.approx(phi(z), abs=1e-9)
        i = inputs("gbm_interval_upper", seed)
        s, mu, sg, t = i["s0"], i["mu"], i["sigma"], i["horizon"]
        # z = 1.96, as both phrasings of the question state
        want = s * math.exp((mu - sg * sg / 2) * t + 1.96 * sg * math.sqrt(t))
        assert key("gbm_interval_upper", seed).value == pytest.approx(want)


def test_gbm_interval_upper_states_z_and_its_key_follows_it():
    for phrasing_seed in range(40):
        example = tasks.generate("gbm_interval_upper", seed=phrasing_seed, lang="en")
        assert "z = 1.96" in example.prompt
        vietnamese = tasks.generate("gbm_interval_upper", seed=phrasing_seed, lang="vi")
        assert "z = 1,96" in vietnamese.prompt
    # seed 15: the stated z gives 177.246 and the exact quantile 177.244, so 177.25 is right
    example = tasks.generate("gbm_interval_upper", seed=15, lang="en")
    assert verify.score(example.answer, "Final answer: 177.25") == 1.0


def test_roll_spread_matches_the_serial_covariance_of_price_changes():
    for seed in SEEDS:
        p = inputs("roll_spread_est", seed)["prices"]
        dp = [b - a for a, b in zip(p, p[1:], strict=False)]
        x, y = dp[1:], dp[:-1]
        cov = statistics.covariance(x, y)  # sample covariance of the 6 pairs, divisor 5
        assert cov < 0
        assert key("roll_spread_est", seed).value == pytest.approx(2 * math.sqrt(-cov), abs=1e-9)


def test_ofi_matches_the_four_term_definition():
    for seed in SEEDS:
        i = inputs("ofi_event", seed)
        pb0, qb0, pa0, qa0 = i["before"]
        pb1, qb1, pa1, qa1 = i["after"]
        e = (
            (qb1 if pb1 >= pb0 else 0)
            - (qb0 if pb1 <= pb0 else 0)
            - (qa1 if pa1 <= pa0 else 0)
            + (qa0 if pa1 >= pa0 else 0)
        )
        assert key("ofi_event", seed).value == e


def markout_bps(side: int, fill: float, later: float) -> float:
    return side * (later - fill) / fill * 1e4


def test_markout_keys_match_the_definition_and_net_edge_subtracts_the_fee():
    for seed in SEEDS:
        i = inputs("maker_markout", seed)
        assert key("maker_markout", seed).value == pytest.approx(
            markout_bps(i["side"], i["fill"], i["later"])
        )
        j = inputs("maker_net_edge", seed)
        marks = [markout_bps(side, price, later) for side, price, _, later in j["fills"]]
        want = statistics.fmean(marks) - j["fee_bps"]
        assert key("maker_net_edge", seed).value == pytest.approx(want)


def test_a_maker_markout_splits_into_capture_and_drift():
    for seed in SEEDS:
        i = inputs("maker_markout", seed)
        side, mid, later, fill = i["side"], i["mid"], i["later"], i["fill"]
        capture = side * (mid - fill) / fill * 1e4
        drift = side * (later - mid) / fill * 1e4
        assert key("maker_markout", seed).value == pytest.approx(capture + drift)
        assert capture == pytest.approx(
            i["half"] / fill * 1e4
        )  # a resting order earns half a spread


def test_avellaneda_stoikov_quotes_match_the_published_formulas():
    for seed in SEEDS:
        i = inputs("as_quotes", seed)
        r = i["mid"] - i["q"] * i["gamma"] * i["sigma"] ** 2 * i["tau"]
        spread = i["gamma"] * i["sigma"] ** 2 * i["tau"] + 2 / i["gamma"] * math.log(
            1 + i["gamma"] / i["k"]
        )
        value = key("as_quotes", seed).value
        assert value["bid"] == pytest.approx(r - spread / 2)
        assert value["ask"] == pytest.approx(r + spread / 2)


def glft(a: float, k: float, gamma: float, sigma: float) -> tuple[float, float]:
    """Half-spread and skew of the stationary quotes with order size 1 and xi = gamma."""
    c1 = math.log(1 + gamma / k) / gamma
    c2 = math.sqrt(gamma / (2 * a * k) * (1 + gamma / k) ** (k / gamma + 1))
    return c1 + 0.5 * sigma * c2, sigma * c2


def test_glft_keys_match_the_closed_form_and_inventory_shifts_both_quotes_down():
    for seed in SEEDS:
        i = inputs("glft_half_spread", seed)
        half, _ = glft(i["a"], i["k"], i["gamma"], i["sigma"])
        assert key("glft_half_spread", seed).value == pytest.approx(half)
        j = inputs("glft_skewed_quote", seed)
        half, skew = glft(j["a"], j["k"], j["gamma"], j["sigma"])
        value = key("glft_skewed_quote", seed).value
        assert value["bid"] == pytest.approx(j["fair"] - half - skew * j["q"])
        assert value["ask"] == pytest.approx(j["fair"] + half - skew * j["q"])
    long_ = tasks.generate("glft_skewed_quote", seed=0, lang="en").answer.value
    assert long_["ask"] - long_["bid"] == pytest.approx(
        2 * glft(**{k: inputs("glft_skewed_quote", 0)[k] for k in ("a", "k", "gamma", "sigma")})[0]
    )


def test_square_root_impact_key_is_y_sigma_root_participation_in_bps():
    for seed in SEEDS:
        i = inputs("sqrt_impact_cost", seed)
        want = i["y"] * i["sigma"] * math.sqrt(i["size"] / i["volume"]) * 1e4
        assert key("sqrt_impact_cost", seed).value == pytest.approx(want)


def test_latency_quantile_is_the_type_7_interpolated_percentile():
    for seed in SEEDS:
        delays = sorted(inputs("feed_latency_quantile", seed)["delays_ms"])
        pos = 0.9 * (len(delays) - 1)
        lo = math.floor(pos)
        want = delays[lo] + (delays[lo + 1] - delays[lo]) * (pos - lo)
        assert key("feed_latency_quantile", seed).value == pytest.approx(want)
        assert want == pytest.approx(statistics.quantiles(delays, n=10, method="inclusive")[8])


def _queue_at(rate: int, service_us: int, seconds: int) -> tuple[float, float]:
    """Discrete-event run of one FIFO server fed a message every 1/rate s from an empty queue,
    nothing dropped: (wait of the message arriving at `seconds`, age of the message in service
    then), in ms.  The clock counts integer units of 1/(rate·10⁶) s, so it is exact."""
    gap, service, horizon = 10**6, service_us * rate, seconds * rate * 10**6
    free, arrival, age = 0, 0, None
    while arrival < horizon:
        start = max(arrival, free)
        free = start + service
        if start <= horizon < free:
            age = horizon - arrival
        arrival += gap
    ms = 1e3 / (rate * 10**6)
    return (max(arrival, free) - arrival) * ms, age * ms


def test_queue_backlog_key_is_the_wait_the_question_asks_for():
    # an overloaded queue has two delays at time T: the wait of a message that arrives at T and
    # the age of the message being processed at T; they differ, and the key must be the one asked
    for seed in SEEDS:
        i = inputs("queue_backlog", seed)
        wait, age = _queue_at(int(i["rate"]), i["service_us"], i["seconds"])
        answer = key("queue_backlog", seed)
        prompt = tasks.generate("queue_backlog", seed=seed, lang="en").prompt
        arriving = f"a message that arrives {i['seconds']} seconds after the start wait"
        asked = wait if arriving in prompt else age
        assert verify.score(answer, f"Final answer: {asked:.1f} ms") == 1.0, seed
        assert verify.score(answer, f"Final answer: {age:.1f} ms") == 0.0, seed


def test_notional_is_price_times_size_in_exact_decimals():
    for seed in SEEDS:
        i = inputs("notional_ticks_lots", seed)
        notional = Decimal(i["ticks"]) * Decimal(i["tick"]) * Decimal(i["lots"]) * Decimal(i["lot"])
        assert key("notional_ticks_lots", seed).value == pytest.approx(float(notional), abs=1e-6)


def test_ab_keys_match_welch_and_the_two_arm_sample_size_formula():
    for seed in SEEDS:
        i = inputs("ab_welch_t", seed)
        a, b = i["a"], i["b"]
        se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
        assert key("ab_welch_t", seed).value == pytest.approx(
            (statistics.fmean(a) - statistics.fmean(b)) / se
        )
        j = inputs("ab_blocks_needed", seed)
        # z = 1.96 and 0.84, as the question states, in exact arithmetic
        n = math.ceil(Fraction(2) * Fraction("2.8") ** 2 * j["sd"] ** 2 / j["effect"] ** 2)
        assert key("ab_blocks_needed", seed).value == n


def test_ab_blocks_needed_takes_an_exact_whole_number_of_blocks_as_it_is():
    # sd 100, effect 40: 2 × 7.84 × 100² / 40² = 156800 / 1600 = 98 exactly, so 98 blocks
    for seed in range(400):
        example = tasks.generate("ab_blocks_needed", seed=seed, lang="en")
        if example.meta["inputs"] == {"sd": 100, "effect": 40}:
            break
    else:
        raise AssertionError("no problem with sd 100 and effect 40 in 400 seeds")
    assert example.answer.value == 98
    assert example.response().rstrip().endswith("98 blocks")
    assert "98.00 → 98" in example.response()


RIGHT = {
    "concept_strict_loose": "Inventory management, sizing and hedging.",
    "concept_timestamp": "The one that corresponds to matching-engine time.",
    "concept_ab_vs_sim": "How your own orders move the market, your market impact.",
}


@pytest.mark.parametrize("name", RIGHT)
def test_concept_keys_point_at_the_documented_option(name):
    for seed in SEEDS:
        ex = tasks.generate(name, seed=seed, lang="en")
        options = dict(re.findall(r"^([A-D])\. (.+)$", ex.prompt, re.M))
        assert len(options) == 4 and options[ex.answer.value] == RIGHT[name]
    letters = {tasks.generate(name, seed=s, lang="en").answer.value for s in range(24)}
    assert len(letters) >= 3  # the right option moves around


def test_exercise_object_exposes_the_seed_and_the_generator_it_came_from():
    ex = exercise("market_making", 4, "ann", "en")
    again = tasks.generate(ex.task, seed=ex.seed, lang="en")
    assert ex.task == "maker_markout" and ex.prompt == again.prompt
