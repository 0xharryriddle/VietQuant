"""Fund runner and report: determinism, accounting invariants, trial counting, strict spec."""

from __future__ import annotations

import copy
import json
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.fund import runner
from vietquant.fund.runner import (
    DEMO_SPEC,
    FundConfigError,
    UniverseSource,
    demo_spec,
    parse_fund_spec,
    register_universe_source,
    run_fund,
    universe_sources,
)
from vietquant.research.study import Study

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "fund" / "global_multistrat.json"
TOL = Decimal("1e-12")


def small_spec(**over) -> dict:
    """Three pods (futures time-series momentum, universe carry, 7-day crypto risk parity),
    monthly dealing, a gated redemption: about 0.3 s to run."""
    spec = {
        "title": "Test fund",
        "seed": 11,
        "universe": {
            "synthetic_global": {
                "start": "2022-01-03",
                "periods": 300,
                "symbols": ["ES", "NQ", "ZN", "6E", "GC", "CL", "BTCUSDT", "ETHUSDT"],
            }
        },
        "pods": [
            {
                "name": "tsmom",
                "strategy": {
                    "name": "tsmom",
                    "params": {
                        "lookback": 60,
                        "vol_target": 0.1,
                        "max_leverage": 3,
                        "rebalance_every": 10,
                    },
                },
                "symbols": ["ES", "NQ", "ZN"],
                "capital": 10_000_000,
            },
            {
                "name": "carry",
                "strategy": {
                    "name": "carry",
                    "params": {"carry": "universe", "gross": 1.0, "rebalance_every": 10},
                },
                "symbols": ["6E", "GC", "CL", "ZN"],
                "capital": 10_000_000,
                "costs": {"commission_bps": "0.5"},
            },
            {
                "name": "crypto",
                "strategy": {
                    "name": "risk_parity_vol_target",
                    "params": {
                        "window": 30,
                        "target_vol": 0.15,
                        "max_leverage": 2,
                        "periods_per_year": 365,
                        "rebalance_every": 7,
                    },
                },
                "symbols": ["BTCUSDT", "ETHUSDT"],
                "capital": 10_000_000,
            },
        ],
        "platform": {
            "allocation": {"kind": "equal"},
            "vol_target": {"target": 0.10, "window": 40, "min_obs": 20, "max_leverage": 3},
            "costs": {"payout_rate": 0.2, "payout_period": 126, "pass_through_bps": 50},
        },
        "fund": {
            "terms": {
                "management_rate": "0.02",
                "performance_rate": "0.20",
                "crystallisation": "quarterly",
            },
            "dealing": "monthly",
            "fund_gate": "0.2",
            "expenses": {"administration": 30000},
            "investors": [
                {
                    "name": "Ann",
                    "orders": [{"date": "2022-02-28", "kind": "subscribe", "amount": 5000000}],
                },
                {
                    "name": "Bo",
                    "orders": [
                        {"date": "2022-04-29", "kind": "subscribe", "amount": 3000000},
                        {"date": "2022-09-30", "kind": "redeem", "fraction": 0.9},
                    ],
                },
            ],
        },
        "risk": {
            "limits": [
                {"name": "gross", "kind": "gross", "bound": 20},
                {"name": "var", "kind": "var", "bound": 0.5},
            ]
        },
        "analysis": {"benchmark": "ES", "risk_free": 0.02},
    }
    spec.update(over)
    return spec


@pytest.fixture(scope="module")
def run():
    return run_fund(small_spec())


# ------------------------------------------------------------------ determinism


def test_run_is_deterministic_per_seed() -> None:
    a, b = run_fund(small_spec()), run_fund(small_spec())
    assert json.dumps(a.report().to_dict(), sort_keys=True) == json.dumps(
        b.report().to_dict(), sort_keys=True
    )
    assert a.admin.points[-1].nav == b.admin.points[-1].nav
    other = run_fund(small_spec(), seed=12)
    assert other.seed == 12 and other.admin.points[-1].nav != a.admin.points[-1].nav


# ------------------------------------------------------------------ accounting identities


def test_investor_capital_sums_to_nav_and_books_reconcile(run) -> None:
    assert all(v < TOL for v in run.admin.invariants().values()), run.admin.invariants()
    last = run.admin.points[-1]
    assert sum(last.capital.values()) == pytest.approx(last.nav, abs=Decimal("1e-9"))
    assert last.nav > 0
    # the report's own check: closing capital of all investors is the fund NAV
    rep = run.report().to_dict()
    closing = sum(Decimal(i["closing"]) for i in rep["investors"])
    assert abs(closing - Decimal(rep["nav"]["nav"])) <= Decimal("0.02")
    assert rep["nav"]["capital_total"] == rep["nav"]["nav"]


def test_fees_reconcile_by_kind_and_by_investor(run) -> None:
    by_kind = run.admin.fees_by_kind()
    stm = [run.admin.statement(i) for i in run.admin.investors]
    assert sum(s.management_fee for s in stm) == pytest.approx(by_kind["management"], abs=TOL)
    assert sum(s.expenses for s in stm) == pytest.approx(by_kind["expenses"], abs=TOL)
    perf = (
        by_kind.get("performance_crystallised", 0)
        + by_kind.get("performance_redemption", 0)
        + by_kind.get("performance_accrual", 0)
    )
    assert perf > 0
    assert sum(s.performance_fee for s in stm) == pytest.approx(perf, abs=Decimal("1e-9"))
    # gross P&L = net P&L + management + expenses + performance fee (per investor and in total)
    for s in stm:
        assert s.gross_pnl + s.income - s.management_fee - s.expenses - s.performance_fee - (
            s.redemption_fee
        ) == pytest.approx(s.net_pnl, abs=Decimal("1e-9"))
    rep = run.report().to_dict()
    total = Decimal(rep["fees"]["management"]) + Decimal(rep["fees"]["expenses"])
    total += Decimal(rep["fees"]["performance"])
    assert abs(total - Decimal(rep["fees"]["total"])) <= Decimal("0.02")


def test_pod_pnl_sums_to_firm_gross_pnl_before_costs(run) -> None:
    p = run.platform
    for t in range(len(p.leverage)):
        assert sum(p.pod_pnl[n][t] for n in p.names) == pytest.approx(p.firm_gross_pnl[t], abs=1e-6)
        by_capital = sum(p.capital[n][t] * run.pods[i].returns[t] for i, n in enumerate(p.names))
        assert by_capital == pytest.approx(p.firm_gross_pnl[t], abs=1e-6)
    # costs and payouts are the only wedge between firm gross and net P&L
    wedge = sum(p.firm_gross_pnl) - sum(p.firm_net_pnl)
    costs = sum(sum(p.pass_through[n]) + sum(p.payout[n]) for n in p.names)
    assert wedge == pytest.approx(costs, abs=1e-6) and costs > 0
    assert run.firm_returns == p.firm_returns
    # the administrator saw the platform return series
    rep = run.report().to_dict()
    assert sum(1 for r in rep["nav_path"] if r["gross_return"] is not None) == len(run.dates) - 1


def test_timeline_is_weekdays_and_crypto_pod_is_compounded(run) -> None:
    assert all(d.weekday() < 5 for d in run.dates)
    crypto = next(p for p in run.pods if p.name == "crypto")
    assert len(crypto.returns) == len(run.dates) - 1
    assert len(crypto.result.timestamps) > len(run.dates)  # 7-day bars
    # Monday return compounds Fri->Mon: Saturday and Sunday bars are inside the window
    rets = [None, *crypto.result.returns()]
    stamps = crypto.result.timestamps
    k = next(i for i, d in enumerate(run.dates) if d.weekday() == 0 and i > 100)
    lo, hi = run.timeline[k - 1], run.timeline[k]
    acc = 1.0
    for t, r in zip(stamps, rets, strict=True):
        if lo < t <= hi and r is not None:
            acc *= 1 + r
    assert crypto.returns[k - 1] == pytest.approx(acc - 1, abs=1e-12)


def test_gate_carries_part_of_a_redemption(run) -> None:
    carried = [t for t in run.admin.transactions if t.status == "carried"]
    assert carried and carried[0].investor == "Bo"
    assert run.report().to_dict()["nav"]["carried_redemptions"]


# ------------------------------------------------------------------ report


def test_report_is_json_safe_and_complete(run) -> None:
    rep = run.report()
    data = rep.to_dict()
    json.dumps(data, allow_nan=False)
    assert data["disclaimer"].startswith("SIMULATION")
    for key in ("nav", "fees", "investors", "pods", "performance", "risk", "invariants"):
        assert data[key]
    assert len(data["pods"]) == 3 and {p["name"] for p in data["pods"]} == {
        "tsmom",
        "carry",
        "crypto",
    }
    risk = data["risk"]
    assert risk["exposures"]["gross"] > 0 and risk["var"]["var"] > 0 and risk["var"]["es"] > 0
    assert {s["scenario"] for s in risk["stress"]} == {"equity_crash", "rates_shock", "usd_rally"}
    assert [r["status"] for r in risk["limits"]] == ["ok", "ok"]
    assert data["performance"]["hac"]["n_obs"] > 100
    assert data["performance"]["smoothing"]["observed_sharpe"] is not None
    assert data["research"]["study"] is None


def test_markdown_has_letter_and_risk_sections(run) -> None:
    md = run.report().to_markdown()
    assert md.count("SIMULATION") >= 2
    for heading in (
        "## Letter to investors",
        "## Monthly net returns",
        "## Fees",
        "## Investors",
        "## Pods",
        "### VaR and expected shortfall",
        "### Stress tests",
        "### Liquidity",
        "### Limits",
        "## Return quality",
        "## Research integrity",
    ):
        assert heading in md
    assert "HAC alpha against ES" in md and "Smoothing-adjusted monthly Sharpe" in md


def test_html_is_self_contained_and_themed(run) -> None:
    html = run.report().to_html()
    assert html.startswith("<!doctype html>") and "SIMULATION" in html
    assert "<script" not in html and "@import" not in html and "<link" not in html
    assert " src=" not in html and "href=" not in html
    assert html.count("<svg") >= 3  # one SVG per chart, themed by CSS variables
    assert "svg-light" not in html and "var(--text)" in html and 'fill="#ffffff"' not in html
    assert "<title>Test fund (simulation)</title>" in html  # suffix added once
    assert 'fill-opacity="0.12"' in html and "font-family: var(--font-ui)" in html
    assert "ui-monospace" not in html.split("</style>")[1]  # no mono outside tokens
    assert html.count('<th class="t">') > 5  # text columns left-aligned in the header too
    assert "Gross P&amp;L (USD)" in html and "Pass-through costs (USD)" in html
    assert "--accent" in html  # design tokens inlined
    assert "https://" not in html.replace("http://www.w3.org/2000/svg", "")


def test_report_escapes_user_text() -> None:
    spec = small_spec(title="<img src=x onerror=alert(1)> & co")
    html = run_fund(spec).report().to_html()
    assert "<img" not in html and "&lt;img" in html


# ------------------------------------------------------------------ study


def test_every_pod_backtest_is_a_counted_trial(tmp_path: Path) -> None:
    study = Study.open("fundtrials", path=tmp_path / "s.db")
    first = run_fund(small_spec(), study=study)
    assert study.n_trials == 3 and len(first.trial_ids) == 3 and first.n_trials == 3
    assert {t.source for t in study.trials()} == {"user"}
    for pod, trial in zip(first.pods, study.trials(), strict=True):
        assert pod.summary["periods_per_year"] == trial.periods_per_year
        assert trial.risk_free == 0.02
        assert trial.annualized_sharpe == pytest.approx(pod.summary["sharpe"])
    run_fund(small_spec(), study=study, study_source="agent")
    assert study.n_trials == 6
    data = first.report().to_dict()
    assert data["research"]["trials_this_run"] == 3 and data["research"]["study"] == "fundtrials"
    assert all(p["trial_id"] for p in data["pods"])


def test_pod_trials_carry_the_fingerprint_of_the_whole_universe(tmp_path: Path) -> None:
    from vietquant.experiments import fingerprint
    from vietquant.fund.runner import sources

    study = Study.open("prints", path=tmp_path / "s.db")
    run_fund(small_spec(), study=study)
    run_fund(small_spec(), study=study, seed=12)
    prints = [t.data_fingerprint for t in study.trials(with_returns=False)]
    fs = parse_fund_spec(small_spec())
    universe = sources.get(fs.source).build(fs.universe, 11).data
    # every pod of a run shares the universe's hash, not one of its own symbol subset
    assert prints[:3] == [fingerprint(universe)] * 3
    assert len(set(prints[3:])) == 1 and prints[3] != prints[0]


def test_study_block_and_argument_are_exclusive(tmp_path: Path) -> None:
    spec = small_spec(study={"name": "blk", "path": str(tmp_path / "b.db")})
    assert run_fund(spec).n_trials == 3
    with pytest.raises(FundConfigError, match="not both"):
        run_fund(spec, study=Study.open("x", path=tmp_path / "c.db"))


# ------------------------------------------------------------------ strict spec


def _bad(mutate, match: str) -> None:
    spec = copy.deepcopy(small_spec())
    mutate(spec)
    with pytest.raises(FundConfigError, match=match):
        parse_fund_spec(spec)


def test_errors_name_the_field_path() -> None:
    _bad(lambda s: s.update(bogus=1), r"spec has unknown keys \['bogus'\]")
    _bad(lambda s: s["pods"][1].update(capital=-5), r"pods\[1\]\.capital")
    _bad(lambda s: s["pods"][2]["strategy"].update(name="nope"), r"pods\[2\]\.strategy\.name")
    _bad(lambda s: s["pods"][0].update(symbols=[]), r"pods\[0\]\.symbols")
    _bad(lambda s: s["pods"][0].update(extra=1), r"pods\[0\] has unknown keys")
    _bad(lambda s: s["pods"][1].update(name="tsmom"), "distinct names")
    _bad(lambda s: s["pods"][1]["costs"].update(commission_bps="x"), r"pods\[1\]\.costs")
    _bad(lambda s: s["pods"][0].update(financing={"rollover": 0.01}),
         r"pods\[0\]\.financing has unknown keys \['rollover'\]")  # fmt: skip
    _bad(lambda s: s["pods"][0].update(financing={"cash_apr": -0.01}),
         r"pods\[0\]\.financing\.cash_apr")  # fmt: skip
    _bad(lambda s: s["pods"][0].update(financing={"borrow_apr": 3}),
         r"pods\[0\]\.financing\.borrow_apr must be an annual rate")  # fmt: skip
    _bad(lambda s: s["fund"]["terms"].update(management_rate="2"), r"fund\.terms")
    _bad(lambda s: s["fund"]["terms"].update(day_count="30/360"), r"fund\.terms\.day_count")
    _bad(lambda s: s["fund"].update(method="magic"), r"fund\.method")
    _bad(lambda s: s["fund"]["investors"][0]["orders"][0].update(date="2022-13-01"),
         r"fund\.investors\[0\]\.orders\[0\]\.date")  # fmt: skip
    _bad(lambda s: s["fund"]["investors"][1]["orders"][1].update(amount=5),
         r"fund\.investors\[1\]\.orders\[1\]")  # fmt: skip
    _bad(lambda s: s["fund"]["investors"][1].update(name="Ann"), "repeated")
    _bad(lambda s: s["fund"]["investors"][0].update(orders=[]), r"fund\.investors\[0\]\.orders")
    _bad(lambda s: s["platform"]["allocation"].update(kind="x"), r"platform\.allocation\.kind")
    _bad(lambda s: s["platform"]["vol_target"].pop("target"), r"platform\.vol_target")
    _bad(lambda s: s["risk"]["limits"][0].update(kind="x"), r"risk\.limits\[0\]")
    _bad(lambda s: s["risk"].update(level=2), r"risk\.level")
    _bad(lambda s: s["universe"]["synthetic_global"].update(periods=2), r"periods")
    _bad(lambda s: s["universe"].update(other={}), "exactly one")
    _bad(lambda s: s["analysis"].update(risk_free="a"), r"analysis\.risk_free")
    _bad(lambda s: s["fund"].pop("investors"), r"fund is missing \['investors'\]")


def test_run_rejects_unknown_symbols_and_benchmark() -> None:
    spec = small_spec()
    spec["pods"][0]["symbols"] = ["ES", "NOPE"]
    with pytest.raises(FundConfigError, match=r"pods\[0\]\.symbols .*NOPE"):
        run_fund(spec)
    spec = small_spec()
    spec["analysis"]["benchmark"] = "SPY"
    with pytest.raises(FundConfigError, match="analysis.benchmark"):
        run_fund(spec)
    spec = small_spec()
    spec["universe"]["synthetic_global"]["symbols"] = ["ES", "BOGUS"]
    with pytest.raises(FundConfigError, match="universe.synthetic_global"):
        run_fund(spec)
    spec = small_spec()
    spec["fund"]["investors"] = [{"name": "R", "orders": [
        {"date": "2022-05-31", "kind": "redeem", "fraction": 0.5}]}]  # fmt: skip
    with pytest.raises(FundConfigError, match="at least one subscription"):
        run_fund(spec)


def test_example_spec_parses_with_the_documented_shape() -> None:
    fs = parse_fund_spec(json.loads(EXAMPLE.read_text()))
    assert [p.strategy for p in fs.pods] == [
        "tsmom",
        "carry",
        "trend_following",
        "risk_parity_vol_target",
    ]
    assert fs.n_investors == 3 and fs.method == "series" and fs.dealing == "quarterly"
    assert fs.terms.management_rate == Decimal("0.02") and fs.terms.performance_rate == Decimal(
        "0.2"
    )
    assert fs.terms.high_water_mark and fs.terms.crystallisation == "annual"
    assert fs.ladder is not None and fs.ladder.cut_loss == 0.05 and fs.fund_gate == Decimal("0.15")
    assert any(o.kind == "redeem" for i in fs.investors for o in i.orders)


# ------------------------------------------------------------------ extension point


def test_universe_source_extension_point() -> None:
    base = runner.sources.get("synthetic_global")

    def parse(value, path):
        params = base.parse(value, path)
        params["note"] = "vendor"
        return params

    register_universe_source(UniverseSource("vendor_bars", parse, base.build))
    try:
        assert "vendor_bars" in universe_sources()
        with pytest.raises(ValueError, match="already registered"):
            register_universe_source(UniverseSource("vendor_bars", parse, base.build))
        spec = small_spec()
        spec["universe"] = {"vendor_bars": spec["universe"]["synthetic_global"]}
        assert run_fund(spec).admin.points[-1].nav == run_fund(small_spec()).admin.points[-1].nav
    finally:
        runner.sources.unregister("vendor_bars")
    assert "vendor_bars" not in universe_sources()


def test_universe_sources_slot_plug_disable_and_type_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vietquant import layers
    from vietquant.plugins import PluginError

    monkeypatch.setattr(layers, "_session", {})
    registry = layers.slot("universe_sources")
    assert registry is runner.sources and registry.names() == ["synthetic_global"]
    assert registry.group == "vietquant.universe_sources"
    base = registry.get("synthetic_global")
    seen: list[int] = []

    def build(params, seed):
        seen.append(seed)
        return base.build(params, seed)

    spec = small_spec()
    block = spec["universe"].pop("synthetic_global")
    spec["universe"] = {"plugged_bars": block}
    layers.plug(
        "universe_sources", "plugged_bars", UniverseSource("plugged_bars", base.parse, build)
    )
    try:
        assert parse_fund_spec(spec).source == "plugged_bars"
        assert run_fund(spec).admin.points[-1].nav == run_fund(small_spec()).admin.points[-1].nav
        assert seen
    finally:
        layers.unplug("universe_sources", "plugged_bars")
    with pytest.raises(FundConfigError, match="universe.plugged_bars is not a registered source"):
        parse_fund_spec(spec)

    parsed = parse_fund_spec(small_spec())
    layers.disable("universe_sources", "synthetic_global")
    try:
        assert universe_sources() == []
        with pytest.raises(FundConfigError, match="universe.synthetic_global: .*switched off"):
            parse_fund_spec(small_spec())
        with pytest.raises(ValueError, match="switched off"):
            run_fund(parsed)
    finally:
        layers.enable("universe_sources", "synthetic_global")
    assert parse_fund_spec(small_spec()).source == "synthetic_global"

    for wrong in (base.build, {"name": "wrong"}, UniverseSource):
        with pytest.raises(PluginError, match="is not a vietquant.fund.runner.UniverseSource"):
            layers.plug("universe_sources", "wrong_type", wrong)
    assert "wrong_type" not in registry.known()


def test_demo_spec_equals_the_example_file_and_is_copied() -> None:
    assert json.loads(EXAMPLE.read_text()) == DEMO_SPEC
    copy_ = demo_spec()
    copy_["pods"].clear()
    assert len(DEMO_SPEC["pods"]) == 4 and parse_fund_spec(demo_spec()).n_investors == 3


def test_pod_table_reconciles_gross_costs_payout_and_net(run) -> None:
    pods = run.report().to_dict()["pods"]
    assert any(p["pass_through"] > 0 for p in pods) and any(p["payout"] > 0 for p in pods)
    for p in pods:
        assert p["gross_pnl"] - p["pass_through"] - p["payout"] == pytest.approx(
            p["net_pnl"], abs=1e-6
        ), p["name"]
        assert p["net_pnl"] / run.platform.total_capital == pytest.approx(p["contribution"])
    assert sum(p["net_pnl"] for p in pods) == pytest.approx(
        sum(run.platform.firm_net_pnl), abs=1e-6
    )


def test_investor_rows_split_booked_and_hypothetical_fees_and_reconcile(run) -> None:
    rep = run.report().to_dict()
    for row in rep["investors"]:
        booked, accrual = Decimal(row["performance_fee_booked"]), row["performance_fee_accrual"]
        total = booked + Decimal(accrual)
        assert abs(total - Decimal(row["performance_fee"])) <= Decimal("0.02"), row["investor"]
        assert abs(Decimal(row["reconciliation_delta"])) < TOL, row["investor"]
    assert "Perf accrual (hypothetical)" in run.report().to_markdown()


# ------------------------------------------------------------------ carry scope


def _carry(sim, pod: str) -> dict:
    return {c.component: c for c in next(p for p in sim.pods if p.name == pod).carry}


def test_carry_scope_discloses_unbooked_carry_without_adding_it(run) -> None:
    tsmom, crypto = _carry(run, "tsmom"), _carry(run, "crypto")
    assert tsmom["futures_carry"].status == "in_price"
    assert tsmom["futures_roll"].status == "not_modelled"
    assert crypto["perp_funding"].status == "booked" and crypto["perp_funding"].amount != 0
    unbooked = tsmom["collateral_interest"]
    assert unbooked.status == "not_booked" and unbooked.amount is None
    assert unbooked.hypothetical is not None and unbooked.hypothetical > 0
    assert any("book no collateral interest" in w for w in run.warnings)
    # the hypothetical interest is a disclosure: without a cash rate no booked number moves
    flat = run_fund(small_spec(analysis={"benchmark": "ES", "risk_free": 0.0}))
    assert flat.firm_returns == run.firm_returns
    assert flat.admin.points[-1].nav == run.admin.points[-1].nav
    assert _carry(flat, "tsmom")["collateral_interest"].hypothetical is None
    assert not any("collateral interest" in w for w in flat.warnings)
    md = run.report().to_markdown()
    assert "### Carry scope" in md and "Hypothetical, not in NAV" in md


def test_booked_collateral_interest_agrees_with_the_first_order_hypothetical() -> None:
    # booking 3 % on each pod's cash moves that interest from the disclosure into the pod P&L;
    # the engine's accrual and the first-order estimate differ only by compounding and sizing
    base = small_spec(analysis={"benchmark": "ES", "risk_free": 0.03})
    booked = copy.deepcopy(base)
    for pod in booked["pods"]:
        pod["financing"] = {"cash_apr": "0.03"}
    a, b = run_fund(base), run_fund(booked)
    for name in ("tsmom", "carry", "crypto"):
        estimate = _carry(a, name)["collateral_interest"]
        posted = _carry(b, name)["collateral_interest"]
        assert estimate.status == "not_booked" and posted.status == "booked"
        assert posted.hypothetical is None and posted.amount > 0
        assert float(posted.amount) == pytest.approx(float(estimate.hypothetical), rel=0.05), name
    assert not any("collateral interest" in w for w in b.warnings)
    assert b.admin.points[-1].nav > a.admin.points[-1].nav


def test_fx_spot_rollover_and_short_borrow_are_disclosed_until_booked() -> None:
    spec = small_spec(analysis={"benchmark": "ES", "risk_free": 0.0})
    spec["universe"]["synthetic_global"]["symbols"] = ["ES", "EURUSD", "SPY", "QQQ", "IWM"]
    parity = {"window": 30, "target_vol": 0.1, "max_leverage": 1, "periods_per_year": 252,
              "rebalance_every": 10}  # fmt: skip
    momentum = {"lookback": 60, "skip": 5, "gross": 1.0, "rebalance_every": 10}
    spec["pods"] = [
        {"name": "macro", "symbols": ["EURUSD", "SPY"], "capital": 10_000_000,
         "strategy": {"name": "risk_parity_vol_target", "params": parity}},
        {"name": "etf_ls", "symbols": ["SPY", "QQQ", "IWM"], "capital": 10_000_000,
         "strategy": {"name": "xs_momentum_ls", "params": momentum}},
    ]  # fmt: skip
    first = run_fund(spec)
    macro, etf = _carry(first, "macro"), _carry(first, "etf_ls")
    fx = macro["fx_rollover"]
    assert (fx.status, fx.symbols) == ("not_booked", ("EURUSD",))
    assert (etf["short_borrow"].status, etf["short_borrow"].amount) == ("not_booked", None)
    assert macro["collateral_interest"].hypothetical is None  # no cash rate to size it with
    # the long-short pod holds short sale proceeds in cash: it pays borrow and earns interest
    spec["pods"][1]["financing"] = {"borrow_apr": "0.01", "cash_apr": "0.02"}
    second = run_fund(spec)
    macro, etf = _carry(second, "macro"), _carry(second, "etf_ls")
    assert etf["short_borrow"].status == "booked" and etf["short_borrow"].amount < 0
    interest = etf["collateral_interest"]
    assert interest.status == "booked" and interest.amount > 0
    assert macro["collateral_interest"].status == "not_booked"
    assert macro["fx_rollover"].status == "not_booked"  # the engine has no spot rollover posting
    # the pod that trades EURUSD is named in a run warning; the ETF pod holds no FX
    fx_warnings = [w for w in second.warnings if "FX spot" in w]
    assert len(fx_warnings) == 1 and fx_warnings[0].startswith("macro: trades FX spot (EURUSD)")
    md = second.report().to_markdown()
    assert md.index("- macro: trades FX spot") < md.index("## Letter to investors")


def _levered_spec() -> dict:
    """One 10m SPY/QQQ risk-parity pod sized to three times its equity: it runs negative cash."""
    spec = small_spec(analysis={"benchmark": "SPY", "risk_free": 0.0})
    spec["universe"]["synthetic_global"]["symbols"] = ["ES", "SPY", "QQQ"]
    parity = {"window": 30, "method": "inverse_vol", "target_vol": 0.5, "max_leverage": 3,
              "periods_per_year": 252, "rebalance_every": 10}  # fmt: skip
    spec["pods"] = [{"name": "levered", "symbols": ["SPY", "QQQ"], "capital": 10_000_000,
                     "strategy": {"name": "risk_parity_vol_target", "params": parity}}]  # fmt: skip
    return spec


def _loan_interest(result, apr: Decimal) -> Decimal:
    """Simple ACT/365 interest on each bar's closing loan (negative cash) until the next bar."""
    from vietquant.core.domain import from_ns

    days = [from_ns(t).date() for t in result.timestamps]
    cash = result.cash
    return sum(
        (
            -cash[k - 1] * apr * (days[k] - days[k - 1]).days / 365
            for k in range(1, len(days))
            if cash[k - 1] < 0
        ),
        Decimal(0),
    )


def test_margin_loan_is_charged_at_margin_apr_and_warned_when_unpriced() -> None:
    free = run_fund(_levered_spec())
    pod = free.pods[0]
    loan = _carry(free, "levered")["margin_loan"]
    assert min(pod.result.cash) < -1_000_000  # the pod borrows
    assert (loan.status, loan.amount) == ("not_booked", None)
    assert not any(e.kind == "margin_interest" for e in pod.result.ledger)
    warning = next(w for w in free.warnings if "margin loan not charged" in w)
    assert warning.startswith("levered: ") and "financing.margin_apr" in warning
    md = free.report().to_markdown()
    assert md.index("- levered: margin loan") < md.index("## Letter to investors")
    priced_spec = _levered_spec()
    priced_spec["pods"][0]["financing"] = {"margin_apr": "0.05"}
    priced = run_fund(priced_spec)
    loan = _carry(priced, "levered")["margin_loan"]
    assert loan.status == "booked" and loan.amount < 0
    # the posted interest is 5% ACT/365 on the loan the pod actually carried, bar by bar
    owed = _loan_interest(priced.pods[0].result, Decimal("0.05"))
    assert owed > 100_000 and abs(-loan.amount - owed) < Decimal("1e-6")
    assert not any("margin loan" in w for w in priced.warnings)
    assert priced.admin.points[-1].nav < free.admin.points[-1].nav


def test_report_lists_each_warning_once_under_the_disclaimer_with_its_pods_first() -> None:
    spec = _levered_spec()
    twin = copy.deepcopy(spec["pods"][0])
    twin["name"] = "twin"
    spec["pods"].append(twin)  # the same book twice: the same unpriced loan in both pods
    sim = run_fund(spec)
    loans = [w for w in sim.warnings if "margin loan not charged" in w]
    assert len(loans) == 1 and loans[0].startswith("levered, twin: margin loan not charged: ")
    md = sim.report().to_markdown()
    head = md[: md.index("## Letter to investors")]
    assert head.index("> SIMULATION") < head.index("**Warnings**")
    assert [line[2:] for line in head.splitlines() if line.startswith("- ")] == list(sim.warnings)
    assert md.count("margin loan not charged") == 1
    html = sim.report().to_html()
    start = html.index('<div class="warnings"')
    block = html[start : html.index("</div>", start)]
    assert start < html.index("<h2>") and block.count("<ul>") == 1
    assert block.count("<li>") == len(sim.warnings) and html.count('class="warnings"') == 1


def test_sharpe_bases_are_stated_and_consistent(run) -> None:
    rep = run.report()
    md = rep.to_markdown()
    assert "excess over 2.00% cash, annualised" in md
    sm = rep.performance["smoothing"]
    assert sm["risk_free"] == 0.02 and sm["observed_sharpe"] is not None
    html = rep.to_html()
    assert "daily net returns, excess over 2.00% cash, annualised" in html
