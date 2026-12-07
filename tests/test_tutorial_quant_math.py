"""Tutorial 29 (docs/tutorials/29-quant-mathematics.md): every code block and every number it shows.

The tutorial is one session of Python blocks, each followed by the text it printed.  This test runs
the blocks in order, in one namespace, from the repository root, and compares each printed number
with the one in the page (to the precision printed, plus a small relative slack), so the page
cannot drift from the code.  Further tests assert the substance of the results with tolerances and
check the generators of ``examples/quant_math/vn30f_day.py``.  Everything is synthetic and seeded.
"""

from __future__ import annotations

import importlib.util
import io
import math
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "tutorials" / "29-quant-mathematics.md"
EXAMPLE = ROOT / "examples" / "quant_math" / "vn30f_day.py"

BLOCK = re.compile(r"```python\n(.*?)```\n\s*```text\n(.*?)```", re.S)
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tutorial29_vn30f_day", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _tolerance(token: str) -> float:
    mantissa, _, exponent = token.lower().partition("e")
    decimals = len(mantissa.partition(".")[2])
    unit = 10.0 ** (int(exponent or 0) - decimals)
    return max(2.0 * unit, 2e-3 * abs(float(token)))


def assert_same_output(actual: str, expected: str) -> None:
    """Same text around the numbers; each number equal to the printed precision."""
    assert NUMBER.sub("#", actual) == NUMBER.sub("#", expected)
    got, want = NUMBER.findall(actual), NUMBER.findall(expected)
    for g, w in zip(got, want, strict=True):
        assert abs(float(g) - float(w)) <= _tolerance(w), f"{g} != {w} in {actual!r}"


@pytest.fixture(scope="module")
def session() -> Iterator[dict[str, Any]]:
    """Run every block of the page; return the namespace, the outputs and the elapsed time."""
    import os

    blocks = BLOCK.findall(PAGE.read_text(encoding="utf-8"))
    assert len(blocks) == 13
    saved_path, saved_cwd = list(sys.path), Path.cwd()
    os.chdir(ROOT)
    namespace: dict[str, Any] = {"__name__": "tutorial29"}
    outputs: list[tuple[str, str]] = []
    started = time.perf_counter()
    try:
        for code, expected in blocks:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                exec(compile(code, "<tutorial 29>", "exec"), namespace)  # noqa: S102
            outputs.append((buffer.getvalue(), expected))
        namespace["__elapsed__"] = time.perf_counter() - started
        namespace["__outputs__"] = outputs
        yield namespace
    finally:
        os.chdir(saved_cwd)
        sys.path[:] = saved_path
        sys.modules.pop("vn30f_day", None)


def test_every_block_prints_what_the_page_shows(session: dict[str, Any]) -> None:
    for actual, expected in session["__outputs__"]:
        assert_same_output(actual, expected)


def test_tutorial_runs_in_seconds(session: dict[str, Any]) -> None:
    assert session["__elapsed__"] < 10.0 * _TIME_SCALE


def test_page_links_the_guides_and_labels_the_data() -> None:
    text = PAGE.read_text(encoding="utf-8")
    body = text.split("\n---\n\n", 1)[1] if text.startswith("---\n") else text
    assert body.startswith("# Tutorial 29: Quant mathematics on a VN30F day")
    assert "Everything below is a simulation" in text
    for guide in (
        "quant-math.md",
        "high-frequency-econometrics.md",
        "market-making-and-execution.md",
        "volatility-models.md",
        "statistical-arbitrage.md",
        "numerics.md",
        "synth.md",
        "derivatives.md",
    ):
        assert f"](../{guide})" in text or f"](../{guide}#" in text, guide
    for tutorial in (
        "06-order-books-and-market-making",
        "09-vietnamese-market",
        "25-tick-level-backtesting",
    ):
        assert f"]({tutorial}.md)" in text
        assert (PAGE.parent / f"{tutorial}.md").is_file()


def test_day_realized_measures_and_jump(session: dict[str, Any]) -> None:
    vd = session["vd"]
    truth = vd.DAILY_VOL**2 + (vd.JUMP_SIZE / vd.REFERENCE) ** 2
    assert len(session["times"]) == 10340
    assert [len(s.times) for s in session["segs"]] == [6209, 4131]
    assert [len(s.times) for s in session["bars"]] == [135, 90]
    # noise inflates plain RV; the noise-robust estimators sit near the quadratic variation
    rv = sum(r * r for seg in session["rets"] for r in seg)
    assert rv > 1.2 * truth
    from vietquant.stats import realized_kernel, tsrv

    for estimate in (tsrv(session["segs"]), realized_kernel(session["segs"])):
        assert estimate == pytest.approx(truth, rel=0.05)
    lm = session["lm"]
    assert len(lm.flagged) == 1
    hour, rest = divmod(int(session["end_times"][lm.flagged[0]]), 3600)
    assert (hour, rest // 60) == (13, 45)
    assert lm.statistic > lm.threshold == pytest.approx(4.6001, abs=1e-3)
    assert lm.p_value < 0.01


def test_hawkes_fit_recovers_the_generating_process(session: dict[str, Any]) -> None:
    fit, vd = session["hawkes"], session["vd"]
    truth = (vd.HAWKES.mu, session["true_n"], vd.HAWKES.beta)
    estimate = (fit.mu, fit.branching, fit.beta)
    errors = (fit.se_mu, fit.se_branching, fit.se_beta)
    for e, t, se in zip(estimate, truth, errors, strict=True):
        assert abs(e - t) < 3.0 * se
    assert session["gof"].ks.p_value > 0.05
    assert session["gof"].ljung_box["p_value"][-1] > 0.05
    assert session["pois"].p_value < 1e-6
    branching = session["branching"]
    assert branching.status == "subcritical"
    assert branching.ci[0] < fit.branching < branching.ci[1]


def test_quotes_are_on_the_tick_grid_inside_the_band(session: dict[str, Any]) -> None:
    lo, hi, fair = session["lo"], session["hi"], session["fair"]
    assert (lo, hi) == (1395.0, 1605.0)
    for quote in session["quotes"].values():
        for price in (quote.bid, quote.ask):
            assert lo <= price <= hi
            assert price / 0.1 == pytest.approx(round(price / 0.1), abs=1e-6)
    assert (session["quotes"][5].bid, session["quotes"][5].ask) == (1499.6, 1500.0)
    assert session["quotes"][5].ask < fair  # the model asks the maker to dump inventory
    assert session["quotes"][-3].bid > session["quotes"][0].bid > session["quotes"][5].bid
    from vietquant.optimal import quote_around

    near_ceiling = quote_around(1604.9, 0.5, 0.5, floor=lo, ceiling=hi)
    assert (near_ceiling.bid, near_ceiling.ask) == (1604.4, 1605.0)
    model = session["model"]
    adjustments = [model.adjustments[(i, 1)] for i in range(5)]
    assert adjustments == pytest.approx([-a for a in reversed(adjustments)], abs=1e-9)
    assert adjustments == sorted(adjustments) and max(adjustments) < 0.05
    assert model(1500.0, 1500.1, 25, 25) == pytest.approx(1500.05)
    assert model(1500.0, 1500.1, 45, 5) > 1500.05 > model(1500.0, 1500.1, 5, 45)


def test_liquidation_schedules(session: dict[str, Any]) -> None:
    twap, ac, ow = session["twap"], session["ac"], session["ow"]
    assert twap.trades == pytest.approx([500 / 6] * 6)
    assert sum(ac.trades) == pytest.approx(500.0)
    assert ac.trades[0] > twap.trades[0] > ac.trades[-1]
    assert ac.expected_cost > twap.expected_cost
    assert 0.4 < ac.variance / twap.variance < 0.6
    assert (ow.initial_block, ow.rate) == pytest.approx((100.0, 10.0))
    assert sum(session["blocks"]) == pytest.approx(500.0)
    ac_r, ow_r = session["ac_r"], session["ow_r"]
    assert ac_r.trades == [170, 115, 79, 56, 43, 37]
    assert ow_r.trades == [126, 50, 50, 50, 49, 49, 126]
    assert sum(ac_r.trades) == sum(ow_r.trades) == 500
    assert (ac_r.lot, ac_r.odd_lot) == (1, 0)
    assert ac_r.prices[0] == 1500.0 and ac_r.band == (1395.0, 1605.0)
    # OW cost = (s/2) X + X^2 / (q (rho T + 2)) = 25 + 10 index points x contracts
    from vietquant.optimal import ow_cost

    assert ow_cost(ow, 5000.0, 0.05) == pytest.approx(35.0)


def test_heston_warrant_and_svi_smile(session: dict[str, Any]) -> None:
    from vietquant.derivatives import implied_vol

    price, ratio, heston = session["price"], session["ratio"], session["heston"]
    assert price / ratio == pytest.approx(319.06, abs=0.01)
    assert round(price / ratio, -1) == 320.0
    assert price / ratio < session["flat"] / ratio  # the skew lowers this OTM call
    assert heston.price(25_000.0, 26_000.0, 0.5, 0.04) == pytest.approx(price, rel=1e-9)
    iv = implied_vol(price, 25_000.0, 26_000.0, 0.5, 0.04)
    assert iv == pytest.approx(0.2118, abs=1e-4) and iv < math.sqrt(heston.theta)
    assert heston.feller.ratio == pytest.approx(0.375)
    vols = session["vols"]
    assert vols[0] > vols[5] == pytest.approx(iv) and min(vols) == pytest.approx(0.1961, abs=1e-4)
    svi, arb = session["svi"], session["arb"]
    assert svi.converged and svi.rmse < 2e-5
    assert arb.butterfly_free and arb.wing_ok and arb.min_g > 0.0
    # the slice reproduces the smile in implied-vol terms to well under a vol point
    from vietquant.derivatives import svi_total_variance

    for k, v in zip(session["ks"], vols, strict=True):
        assert math.sqrt(svi_total_variance(svi.params, k) / 0.5) == pytest.approx(v, abs=2e-3)


def test_pair_hedge_and_bands(session: dict[str, Any]) -> None:
    joh, ou, band = session["joh"], session["ou"], session["band"]
    assert joh.rank == 1
    assert joh.trace_stats[0] > joh.trace_crit[0][1] and joh.trace_stats[1] < joh.trace_crit[1][1]
    assert joh.trace_stats[0] == pytest.approx(33.08, abs=0.01)
    assert 0.8 < session["hedge"] < 0.95  # true 0.8, not sharply identified
    assert session["kal"].filtered_beta[-1] == pytest.approx(0.8, abs=0.03)
    assert session["kal"].zscore[-1] == pytest.approx(-2.16, abs=0.01)
    assert ou.kappa > 3.0 * ou.se_kappa and ou.half_life * 252 == pytest.approx(5.2, abs=0.1)
    assert band.entry < ou.theta < band.exit
    assert band.cycle_time * 252 == pytest.approx(16.7, abs=0.1)


def test_generators_are_seeded_and_have_the_tick_structure() -> None:
    vd = _load_example()
    day, again = vd.simulate_day(), vd.simulate_day()
    assert day == again and vd.simulate_day(seed=3) != day
    times, prices = day["times"], day["prices"]
    assert all(b > a for a, b in zip(times, times[1:], strict=False))
    in_am = [vd.OPEN_AM <= t < vd.OPEN_AM + vd.LEN_AM for t in times]
    in_pm = [vd.OPEN_PM <= t < vd.OPEN_PM + vd.LEN_PM for t in times]
    assert all(a or b for a, b in zip(in_am, in_pm, strict=True))
    assert all(round(p / 0.1) * 0.1 == pytest.approx(p, abs=1e-9) for p in prices)
    # the injected jump shows up as one large step at 13:45
    steps = [abs(b - a) for a, b in zip(prices, prices[1:], strict=False)]
    assert max(steps) >= vd.JUMP_SIZE - 1.0
    assert times[steps.index(max(steps)) + 1] >= vd.JUMP_AT
    bar_t, bar_p = vd.minute_bars(times, prices)
    assert len({int(t // 60) for t in bar_t}) == len(bar_t) == 225
    book = vd.simulate_l1(n=500)
    assert set(book) == {"bid", "ask", "bid_size", "ask_size"} and len(book["bid"]) == 500
    assert all(a > b for a, b in zip(book["ask"], book["bid"], strict=True))
    assert all(q >= 1 for q in book["bid_size"] + book["ask_size"])
