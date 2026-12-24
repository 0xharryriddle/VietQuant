"""Exercise bank: every generator's key is reproducible, graded correct and clean."""

from __future__ import annotations

import functools
import math
import re
import statistics
import unicodedata
from datetime import date
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

import pytest

from vietquant import layers
from vietquant.plugins import PluginError
from vietquant.studio.textcheck import compliance_issues
from vietquant.training import build, tasks, verify
from vietquant.training.records import Answer, TrainingDataError

GENERATORS = [g.name for g in tasks.list_generators()]


def test_bank_covers_many_domains() -> None:
    assert len(GENERATORS) >= 36
    assert len({g.domain for g in tasks.list_generators()}) >= 10


@pytest.mark.parametrize("name", GENERATORS)
def test_generator_is_deterministic_graded_and_clean(name: str) -> None:
    for seed in range(3):
        pair = [tasks.generate(name, seed=seed, lang=lang) for lang in ("vi", "en")]
        assert pair[0].group == pair[1].group
        assert pair[0].id != pair[1].id
        for example in pair:
            assert example.to_dict() == tasks.generate(name, seed=seed, lang=example.lang).to_dict()
            assert verify.score(example.answer, example.response()) == 1.0
            text = example.prompt + example.response()
            assert unicodedata.is_normalized("NFC", text)
            assert compliance_issues(text, example.lang) == []
            assert example.final.startswith(tasks.FINAL[example.lang])


def test_simple_return_key_matches_independent_formula() -> None:
    ex = tasks.generate("simple_return", seed=4, lang="en")
    p0, p1 = ex.meta["inputs"]["p0"], ex.meta["inputs"]["p1"]
    assert ex.answer.value == pytest.approx(p1 / p0 - 1, abs=1e-15)


def test_hose_band_key_matches_hand_rounding() -> None:
    ex = tasks.generate("vn_band_hose", seed=9, lang="vi")
    ref = Decimal(ex.meta["inputs"]["reference"])
    ceiling_raw, floor_raw = ref * Decimal("1.07"), ref * Decimal("0.93")

    def tick(price: Decimal) -> int:
        return 10 if price < 10_000 else 50 if price < 50_000 else 100

    ceiling = math.floor(ceiling_raw / tick(ceiling_raw)) * tick(ceiling_raw)
    floor = math.ceil(floor_raw / tick(floor_raw)) * tick(floor_raw)
    assert ex.answer.value == {"floor": floor, "ceiling": ceiling}


def test_hnx_band_questions_are_asked_on_the_last_hnx_session() -> None:
    # HNX shares are suspended from 2026-12-24 and trade on HOSE from 2026-12-28, so an undated
    # HNX question has no current answer; the question names the day, whose rules (±10%, ±30% on
    # a first listing day, 100 VND ticks) give the key
    from vietquant.markets import get_rulebook
    from vietquant.markets.rulebook import halt_on

    book = get_rulebook("vn.hnx")
    assert halt_on(book, date(2026, 12, 23)) is None and halt_on(book, date(2026, 12, 24))
    seen = set()
    for name in ("vn_band_hnx", "vn_band_first_day"):
        for seed in range(30):
            for lang, day in (("en", "23 Dec 2026"), ("vi", "23/12/2026")):
                ex = tasks.generate(name, seed=seed, lang=lang)
                i = ex.meta["inputs"]
                if i["venue"] != "vn.hnx":
                    continue
                seen.add(name)
                assert day in ex.prompt, (name, seed, lang)
                band = Decimal("0.30") if i["first_day"] else Decimal("0.10")
                ref = Decimal(i["reference"]) / 100
                want = {
                    "floor": int((ref * (1 - band)).to_integral(ROUND_CEILING)) * 100,
                    "ceiling": int((ref * (1 + band)).to_integral(ROUND_FLOOR)) * 100,
                }
                assert ex.answer.value == want, (name, seed)
    assert seen == {"vn_band_hnx", "vn_band_first_day"}


def _sortino_all_negative_months(i: dict) -> float | None:
    r = i["returns"]
    down = [x for x in r if x < 0]
    if not down:
        return None
    return statistics.fmean(r) / math.sqrt(sum(x * x for x in down) / len(down)) * math.sqrt(12)


def _calmar_without_the_start_at_1(i: dict) -> float | None:
    equity, peak, worst = 1.0, None, 0.0
    for x in i["returns"]:
        equity *= 1 + x
        peak = equity if peak is None else max(peak, equity)
        worst = min(worst, equity / peak - 1)
    cagr = equity ** (12 / len(i["returns"])) - 1
    return cagr / -worst if worst < 0 else None


def _cvar_mean_beyond_var(i: dict) -> float:
    losses = sorted(-x for x in i["returns"])
    tail = losses[math.ceil(i["level"] * len(losses)) - 1 :]
    return sum(tail) / len(tail)


@functools.cache
def _exact_expected_max(n: int) -> float:
    """E[max of n standard normals] = ∫ x·n·φ(x)·Φ(x)^(n−1) dx, trapezoid rule on [−9, 9]."""
    h, total = 1e-3, 0.0
    for k in range(-9000, 9001):
        x = k * h
        phi = math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
        total += x * n * phi * (0.5 * (1 + math.erf(x / math.sqrt(2)))) ** (n - 1)
    return total * h


def _weighted_mid_swapped(i: dict) -> float:
    share = i["bid_size"] / (i["bid_size"] + i["ask_size"])
    return share * i["bid"] + (1 - share) * i["ask"]


#: Per generator: the phrase of each language that states the key's convention, and the answer
#: under another convention a careful reader could take when the question does not say.
CONVENTIONS = {
    "annualized_volatility": (
        "sample standard deviation",
        "độ lệch chuẩn mẫu",
        lambda i: statistics.pstdev(i["returns"]) * math.sqrt(252),
    ),
    "sharpe_ratio": (
        "sample st",
        "độ lệch chuẩn mẫu",
        lambda i: (
            statistics.fmean(x - i["risk_free"] / 12 for x in i["returns"])
            / statistics.pstdev(i["returns"])
            * math.sqrt(12)
        ),
    ),
    "sortino_ratio": (
        "downside deviation over all months",
        "độ lệch giảm tính trên mọi tháng",
        _sortino_all_negative_months,
    ),
    "calmar_ratio": ("path starting at 1", "bắt đầu từ 1", _calmar_without_the_start_at_1),
    "historical_cvar": (
        "mean of the worst 10% of losses",
        "trung bình 10% mức lỗ tệ nhất",
        _cvar_mean_beyond_var,
    ),
    "information_ratio": (
        "sample st",
        "độ lệch chuẩn mẫu",
        lambda i: (
            statistics.fmean(a - b for a, b in zip(i["fund"], i["benchmark"], strict=True))
            / statistics.pstdev(a - b for a, b in zip(i["fund"], i["benchmark"], strict=True))
            * math.sqrt(12)
        ),
    ),
    "kelly_discrete": (
        "share of winning trades",
        "tỷ lệ lệnh lãi",
        lambda i: statistics.fmean(i["returns"]) / statistics.pvariance(i["returns"]),
    ),
    "min_backtest_length": (
        "(1 − γ)Φ⁻¹(1 − 1/N)",
        "(1 − γ)Φ⁻¹(1 − 1/N)",
        lambda i: (_exact_expected_max(i["trials"]) / i["target"]) ** 2,
    ),
    "weighted_mid": ("I·ask + (1 − I)·bid", "I·ask + (1 − I)·bid", _weighted_mid_swapped),
}


@pytest.mark.parametrize("name", sorted(CONVENTIONS))
def test_every_phrasing_states_the_convention_its_key_follows(name: str) -> None:
    en, vi, other = CONVENTIONS[name]
    distinguished = 0
    for seed in range(60):
        pair = [tasks.generate(name, seed=seed, lang=lang) for lang in ("en", "vi")]
        value = other(pair[0].meta["inputs"])
        if value is None:
            continue
        shown = f"{value * 100:.2f}%" if pair[0].answer.unit == "fraction" else f"{value:.2f}"
        if verify.score(pair[0].answer, f"Final answer: {shown}") == 1.0:
            continue  # both conventions give the same answer on these inputs
        distinguished += 1
        for example, phrase in zip(pair, (en, vi), strict=True):
            assert phrase in example.prompt, (seed, example.lang, example.prompt)
    assert distinguished


def test_kelly_trades_are_wins_or_losses() -> None:
    # a 0.00% trade is neither, so the share of winning trades would depend on an unstated rule
    for seed in range(400):
        returns = tasks.generate("kelly_discrete", seed=seed, lang="en").meta["inputs"]["returns"]
        assert 0.0 not in returns, seed


def test_drawdown_length_has_a_single_reading() -> None:
    # every (peak, trough) pair that reaches the maximum drawdown, found by brute force, must
    # give the same number of periods, else two right answers would be graded apart
    for seed in range(400):
        ex = tasks.generate("drawdown_length", seed=seed, lang="en")
        path = ex.meta["inputs"]["path"]
        depth = {(i, j): path[j] / path[i] - 1 for j in range(len(path)) for i in range(j + 1)}
        worst = min(depth.values())
        lengths = {j - i for (i, j), d in depth.items() if d == worst}
        assert lengths == {ex.answer.value}, seed


def test_vn30f_questions_state_the_rates_their_keys_use() -> None:
    # the margin rate and the cost schedule are profile values, not facts a reader can know
    from vietquant.markets import get_market

    rules = get_market("vn.vn30f")
    margin = f"{float(rules.margin):.0%}"
    fee = f"{int(rules.fees.per_contract):,}"
    bps = f"{float(rules.fees.commission_bps):.2f}"
    for seed in range(12):
        for lang, sep in (("en", (",", ".")), ("vi", (".", ","))):
            assert margin in tasks.generate("vn30f_margin", seed=seed, lang=lang).prompt
            prompt = tasks.generate("vn30f_net_pnl", seed=seed, lang=lang).prompt
            assert fee.replace(",", sep[0]) in prompt and bps.replace(".", sep[1]) in prompt


def test_vietnamese_prompts_write_decimals_with_a_comma() -> None:
    # "0.001" in Vietnamese text reads as one (a thousands dot); a matrix needs "; " between
    # entries that are written "0,0144"
    for seed in range(20):
        prompt = tasks.generate("notional_ticks_lots", seed=seed, lang="vi").prompt
        i = tasks.generate("notional_ticks_lots", seed=seed, lang="en").meta["inputs"]
        assert re.search(r"(?<![\d.])0\.\d", prompt) is None, prompt
        assert i["tick"].replace(".", ",") in prompt and i["lot"].replace(".", ",") in prompt
        for name in ("cholesky_entry", "pca_first_share"):
            ex = tasks.generate(name, seed=seed, lang="vi")
            text = re.search(r"\[\[(.*?)\]\]", ex.prompt).group(1)
            rows = [row.split("; ") for row in text.split("]; [")]
            cells = [[float(c.replace(",", ".")) for c in row] for row in rows]
            assert cells == ex.meta["inputs"]["cov"], (name, seed)


def test_bs_call_key_matches_closed_form() -> None:
    ex = tasks.generate("bs_call_price", seed=2, lang="en")
    i = ex.meta["inputs"]
    d1 = (math.log(i["s"] / i["k"]) + (i["r"] + i["sigma"] ** 2 / 2) * i["t"]) / (
        i["sigma"] * math.sqrt(i["t"])
    )
    d2 = d1 - i["sigma"] * math.sqrt(i["t"])

    def n(x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    want = i["s"] * n(d1) - i["k"] * math.exp(-i["r"] * i["t"]) * n(d2)
    assert ex.answer.value == pytest.approx(want, rel=1e-9)


def test_generate_many_counts_languages_and_is_stable() -> None:
    first = tasks.generate_many(None, n=10, seed=5, langs=("vi", "en"))
    assert len(first) == 20
    assert [e.id for e in first] == [e.id for e in tasks.generate_many(None, n=10, seed=5)]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "nope", "seed": 1, "lang": "en"}, "unknown generator"),
        ({"name": "simple_return", "seed": 1, "lang": "fr"}, "lang"),
        ({"name": "simple_return", "seed": -1, "lang": "en"}, "seed"),
    ],
)
def test_generate_rejects_bad_requests(kwargs: dict, match: str) -> None:
    name = kwargs.pop("name")
    with pytest.raises(TrainingDataError, match=match):
        tasks.generate(name, **kwargs)


# ---------------------------------------------------------------------- slot


@pytest.fixture
def switches(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})


def _doubling(rng) -> tasks.Draft:
    x = rng.randrange(1, 50)
    return tasks.Draft(
        inputs={"x": x},
        oracle="tests.doubling",
        answer=Answer("number", float(2 * x)),
        prompts=lambda lang: [f"Double {x}.", f"What is twice {x}?"],
        steps=lambda lang: [f"2 * {x} = {2 * x}"],
        shown=lambda lang: str(2 * x),
    )


def test_generator_slot_lists_the_bank() -> None:
    assert tasks.generators.slot == "task_generators"
    assert tasks.generators.names() == sorted(tasks.GENERATORS) == sorted(GENERATORS)
    assert [g.name for g in tasks.list_generators()] == list(tasks.GENERATORS)
    assert all(i.source == "builtin" for i in tasks.generators.describe())


def test_plugged_generator_is_generated_listed_and_selected(switches) -> None:
    generator = tasks.Generator("doubling", "arithmetic", 1, "Twice a number.", _doubling)
    layers.plug("task_generators", "doubling", generator)
    try:
        ex = tasks.generate("doubling", seed=4, lang="en")
        assert ex.task == "doubling" and ex.domain == "arithmetic"
        assert ex.answer.value == 2 * ex.meta["inputs"]["x"]
        assert ex.id == tasks.generate("doubling", seed=4, lang="en").id
        assert verify.score(ex.answer, ex.final) == 1.0
        assert tasks.list_generators("arithmetic") == [generator]
        assert tasks.list_generators()[-1] is generator
        assert {e.task for e in tasks.generate_many(["doubling"], n=2, seed=1)} == {"doubling"}
        assert build._select({"domains": ["arithmetic"]}) == ["doubling"]
    finally:
        layers.unplug("task_generators", "doubling")
    with pytest.raises(TrainingDataError, match="unknown generator"):
        tasks.generate("doubling", seed=4, lang="en")
    assert len(tasks.list_generators()) == len(GENERATORS)


def test_register_outside_the_bank_plugs_into_the_slot(switches) -> None:
    tasks.register("doubling_too", "arithmetic", 1, "Twice a number.")(_doubling)
    try:
        assert "doubling_too" not in tasks.GENERATORS
        assert tasks.generate("doubling_too", seed=0, lang="vi").task == "doubling_too"
        with pytest.raises(ValueError, match="already defined"):
            tasks.register("simple_return", "arithmetic", 1, "Taken.")(_doubling)
    finally:
        tasks.generators.unregister("doubling_too")


def test_switched_off_generator_is_refused(switches) -> None:
    stable = [e.id for e in tasks.generate_many(None, n=10, seed=5)]
    layers.disable("task_generators", "simple_return")
    try:
        with pytest.raises(TrainingDataError, match="switched off"):
            tasks.generate("simple_return", seed=1, lang="en")
        with pytest.raises(TrainingDataError, match="switched off"):
            tasks.generate_many(["simple_return"], n=1, seed=1)
        assert "simple_return" not in {g.name for g in tasks.list_generators()}
        assert all(e.task != "simple_return" for e in tasks.generate_many(None, n=60, seed=5))
    finally:
        layers.enable("task_generators", "simple_return")
    assert tasks.generate("simple_return", seed=1, lang="en").task == "simple_return"
    assert [e.id for e in tasks.generate_many(None, n=10, seed=5)] == stable


def test_generator_slot_refuses_what_is_not_a_generator(switches) -> None:
    with pytest.raises(PluginError, match="Generator"):
        layers.plug("task_generators", "bare_function", _doubling)
    assert "bare_function" not in tasks.generators.known()
