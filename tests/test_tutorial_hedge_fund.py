"""Tutorial 30 (docs/tutorials/30-global-hedge-fund.md): every code block and every number it shows.

The tutorial is one session of Python blocks, each followed by the text it printed.  This test runs
the blocks in order, in one namespace, from the repository root, and compares each printed number
with the one in the page (to the precision printed, plus a small relative slack), so the page cannot
drift from the code.  Further tests assert the substance of the results: accounting identities,
the gate, the ladder, determinism and rejected input.  Everything is synthetic and seeded.
"""

from __future__ import annotations

import copy
import importlib.util
import io
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "tutorials" / "30-global-hedge-fund.md"
EXAMPLE = ROOT / "examples" / "fund" / "tutorial_hedge_fund.py"

BLOCK = re.compile(r"```python\n(.*?)```\n\s*```text\n(.*?)```", re.S)
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _load_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("tutorial30_hedge_fund", EXAMPLE)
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
    assert NUMBER.sub("#", actual.strip()) == NUMBER.sub("#", expected.strip())
    got, want = NUMBER.findall(actual), NUMBER.findall(expected)
    for g, w in zip(got, want, strict=True):
        assert abs(float(g) - float(w)) <= _tolerance(w), f"{g} != {w} in {actual!r}"


@pytest.fixture(scope="module")
def session() -> Iterator[dict[str, Any]]:
    """Run every block of the page; return the namespace, the outputs and the elapsed time."""
    import os

    blocks = BLOCK.findall(PAGE.read_text(encoding="utf-8"))
    assert len(blocks) == 14
    saved_path, saved_cwd = list(sys.path), Path.cwd()
    os.chdir(ROOT)
    namespace: dict[str, Any] = {"__name__": "tutorial30"}
    outputs: list[tuple[str, str]] = []
    started = time.process_time()  # not the clock: other work on the machine does not count
    try:
        for code, expected in blocks:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                exec(compile(code, "<tutorial 30>", "exec"), namespace)
            outputs.append((buffer.getvalue(), expected))
        namespace["__elapsed__"] = time.process_time() - started
        namespace["__outputs__"] = outputs
        yield namespace
    finally:
        os.chdir(saved_cwd)
        sys.path[:] = saved_path
        sys.modules.pop("tutorial_hedge_fund", None)


def test_every_block_prints_what_the_page_shows(session: dict[str, Any]) -> None:
    for actual, expected in session["__outputs__"]:
        assert_same_output(actual, expected)


def test_tutorial_runs_in_seconds(session: dict[str, Any]) -> None:
    # slow CI runners set VIETQUANT_TEST_TIME_SCALE; on a laptop the tutorial takes about 3 s
    assert session["__elapsed__"] < 5.0 * float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))


def test_page_links_the_guides_and_labels_the_data() -> None:
    text = PAGE.read_text(encoding="utf-8")
    body = text.split("\n---\n\n", 1)[1] if text.startswith("---\n") else text
    assert body.startswith("# Tutorial 30: A global multi-strategy hedge fund")
    assert "Everything below is a simulation" in text
    for guide in (
        "hedge-fund.md",
        "global-markets.md",
        "systematic-strategies.md",
        "fund-platform.md",
        "fund-accounting.md",
        "fund-risk.md",
        "studies.md",
        "plugins.md",
    ):
        assert f"](../{guide})" in text or f"](../{guide}#" in text, guide
    for tutorial in ("01-first-backtest", "24-portfolio-risk-measures"):
        assert f"]({tutorial}.md)" in text
        assert (PAGE.parent / f"{tutorial}.md").is_file()
    assert "mcp.md#fund-simulation" in text


def test_example_spec_parses_and_is_a_fresh_copy() -> None:
    from vietquant.fund.runner import parse_fund_spec

    th = _load_example()
    spec = th.fund_spec()
    fs = parse_fund_spec(spec)
    assert [p.name for p in fs.pods] == [
        "tsmom_futures",
        "carry_fx_futures",
        "trend_following",
        "crypto_risk_parity",
    ]
    spec["pods"].clear()
    assert len(th.fund_spec()["pods"]) == 4
    assert th.fund_spec(method="equalisation_shares")["fund"]["method"] == "equalisation_shares"
    assert th.fund_spec(ladder=None)["platform"]["ladder"] is None


def test_accounting_identities_and_the_gate(session: dict[str, Any]) -> None:
    sim, admin = session["sim"], session["admin"]
    assert max(admin.invariants().values()) < Decimal("1e-12")
    last = admin.points[-1]
    assert abs(sum(last.capital.values()) - last.nav) < Decimal("1e-12")
    redemptions = [t for t in admin.transactions if t.kind == "redeem"]
    assert [t.status for t in redemptions] == ["carried", "filled"]
    # the gate is 15 % of NAV per dealing day: the first redemption is filled in part
    assert redemptions[0].cash != redemptions[0].requested or "carried" in redemptions[0].note
    assert {t.investor for t in admin.transactions} == {
        "Alpha Pension",
        "Beta Endowment",
        "Gamma Family Office",
    }
    assert sim.spec.fund_gate == Decimal("0.15")


def test_series_and_equalisation_agree_to_dust(session: dict[str, Any]) -> None:
    admin, eq = session["admin"], session["eq"].admin
    for name in ("Alpha Pension", "Beta Endowment", "Gamma Family Office"):
        assert abs(admin.statement(name).closing - eq.statement(name).closing) < Decimal("1")


def test_the_ladder_stops_pods_and_changes_the_firm(session: dict[str, Any]) -> None:
    sim = session["sim"]
    events = sim.platform.events
    assert any(e.kind == "terminate" for ev in events.values() for e in ev)
    with_stops = sim.platform.stats()["FIRM"]
    without = session["no_ladder"].platform.stats()["FIRM"]
    assert with_stops.max_drawdown > without.max_drawdown  # shallower with stops
    assert with_stops.total_pnl != without.total_pnl
    assert all(not ev for ev in session["no_ladder"].platform.events.values())


def test_risk_report_has_the_limits_of_the_spec(session: dict[str, Any]) -> None:
    risk = session["sim"].risk
    names = [r.name for r in risk.limits.results]
    assert names == ["gross leverage", "net leverage", "99% one-day VaR", "fund drawdown"]
    assert not risk.limits.breaches
    assert risk.var is not None and 0 < risk.var.var <= risk.var.es


def test_return_quality_numbers(session: dict[str, Any]) -> None:
    sm = session["sim"].analytics["smoothing"]
    assert 0.0 < sm["smoothing_index"] <= 1.0
    hac = session["sim"].analytics["hac"]
    assert hac["lags"] == 5 and hac["n_obs"] > 500
    assert 0.0 <= hac["alpha_p"] <= 1.0
    assert session["lo"].eta > 12**0.5  # negatively autocorrelated monthly returns


def test_report_formats(session: dict[str, Any]) -> None:
    md = session["markdown"]
    assert md.startswith("# Tutorial global multi-strategy fund (simulation)")
    assert "SIMULATION" in md
    html = session["html"]
    assert "<svg" in html and "<script src" not in html


def test_runs_are_deterministic_and_seed_sensitive(session: dict[str, Any]) -> None:
    from vietquant.fund.runner import run_fund

    th = session["th"]
    again = run_fund(th.fund_spec())
    assert again.admin.points[-1].nav == session["admin"].points[-1].nav
    assert again.firm_returns == session["sim"].firm_returns
    other = session["other"]  # the last seed of the tutorial's sweep
    assert other.seed != session["sim"].seed
    assert other.firm_returns != session["sim"].firm_returns


def test_bad_specs_name_the_field() -> None:
    from vietquant.fund.runner import FundConfigError, parse_fund_spec

    th = _load_example()
    spec = th.fund_spec()
    spec["pods"][1]["strategy"]["name"] = "does_not_exist"
    with pytest.raises(FundConfigError, match=r"pods\[1\]\.strategy\.name"):
        parse_fund_spec(spec)
    spec = copy.deepcopy(th.fund_spec())
    spec["fund"]["fund_gate"] = "0"
    with pytest.raises(FundConfigError, match="fund_gate"):
        parse_fund_spec(spec)
    spec = th.fund_spec()
    spec["pods"][0]["symbols"] = ["ES", "NOT_A_SYMBOL"]
    from vietquant.fund.runner import run_fund

    with pytest.raises(FundConfigError):
        run_fund(spec)


def test_catalogue_verification_count_matches_the_docs() -> None:
    from vietquant.fund.universe import FUTURES

    assert len(FUTURES) == 24
    assert sum(1 for f in FUTURES.values() if f.verified == "search-snippet") == 11
