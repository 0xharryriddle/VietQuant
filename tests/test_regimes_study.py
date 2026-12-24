"""The one-config regime study: validation, sections, causality, look-ahead labels."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.core.domain import from_ns
from vietquant.core.spec import _timestamp
from vietquant.data.bars import write_bars_csv
from vietquant.data.spec import load_data
from vietquant.lab import LabConfigError
from vietquant.regimes import REGIME_LABELS
from vietquant.regimes.study import DEMO_REGIME_STUDY, RegimeStudy, run_regime_study
from vietquant.research import validation
from vietquant.viz.dashboard import render_dashboard, validate_payload

ROOT = Path(__file__).resolve().parents[1]
SPEC = {
    "vol_window": 10,
    "dir_window": 10,
    "percentile_window": 80,
    "vol_quantile": 0.6,
    "dir_quantile": 0.5,
    "hysteresis": 0.05,
    "min_duration": 3,
}
MINIMAL: dict[str, Any] = {
    "data": {"synthetic": {"symbols": ["IDX"], "periods": 400, "seed": 5}},
    "spec": SPEC,
}
FULL: dict[str, Any] = {
    "title": "unit study",
    "data": {"synthetic": {"symbols": ["IDX"], "periods": 700, "seed": 5, "jump_intensity": 3}},
    "symbol": "IDX",
    "seed": 3,
    "spec": SPEC,
    "acf": {"nlags": 10},
    "indicators": ["realized_vol", "atr_pct", "efficiency_ratio", "adx", "hurst"],
    "hmm": {"n_states": 2, "features": ["ret", "abs_ret"], "train_end": "2019-10-01T00:00:00Z"},
    "jump": {"n_states": 2, "jump_penalty": 30, "train_end": "2019-10-01T00:00:00Z"},
    "strategies": {
        "trend": {
            "name": "sma_crossover",
            "params": {"fast": 5, "slow": 20},
            "adapt": {"trend_quiet": {"fast": 8, "slow": 30}},
        },
        "reversion": {
            "name": "zscore_reversion",
            "params": {"window": 10, "entry": 1.2, "exit": 0.2, "long_only": True},
        },
    },
    "trades": {
        "risk": "atr:10",
        "indicators": {"er": "efficiency_ratio:10", "vol": "realized_volatility:10"},
        "bins": 3,
        "heatmap": ["vol", "er"],
        "n_boot": 200,
        "snooping": {"n_bins": 10, "n_trials": 20, "n_obs": 100},
    },
    "validation": {
        "indicator": "efficiency_ratio:10",
        "percentile_window": 80,
        "first_is_end": "2019-12-01T00:00:00Z",
        "step": 100,
        "holdout_start": "2020-07-01T00:00:00Z",
        "strategy": "trend",
        "random": {"n": 40, "preserve": "spells"},
        "hysteresis": 0.05,
        "min_duration": 3,
    },
}


@pytest.fixture(autouse=True)
def fresh_holdouts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validation, "_USED", {})


@pytest.fixture(scope="module")
def study() -> RegimeStudy:
    validation._USED.clear()
    result = run_regime_study(copy.deepcopy(FULL))
    validation._USED.clear()
    return result


def cfg(**changes: Any) -> dict[str, Any]:
    out = copy.deepcopy(MINIMAL)
    for key, value in changes.items():
        out[key] = value
    return out


# --------------------------------------------------------------------------- config validation


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"bogus": 1}, "bogus"),
        ({"symbol": "NOPE"}, "symbol"),
        ({"spec": {**SPEC, "shift": 0}}, "spec.shift"),
        ({"spec": {**SPEC, "full_sample": True}}, "spec.full_sample"),
        ({"spec": {**SPEC, "nope": 1}}, "spec: unknown field 'nope'"),
        ({"spec": {**SPEC, "vol_quantile": 2}}, "vol_quantile"),
        ({"acf": {"nlags": 0}}, "acf.nlags"),
        ({"acf": {"nlags": 5, "extra": 1}}, "acf has unknown keys"),
        ({"indicators": ["rsi"]}, "indicators"),
        ({"indicators": ["adx", "adx"]}, "indicators"),
        ({"seed": -1}, "seed"),
        ({"periods_per_year": 0}, "periods_per_year"),
        ({"hmm": {"features": ["nope"]}}, "hmm.features"),
        ({"hmm": {"n_states": 1}}, "hmm.n_states"),
        ({"hmm": {"train_end": "2019-01-01"}}, "hmm.train_end"),
        ({"jump": {"n_states": 5}}, "jump.n_states"),
        ({"jump": {"kinds": ["vol"]}}, "jump.kinds"),
        ({"jump": {"halflives": [0.5]}}, "jump.halflives"),
        ({"jump": {"continuous": 1}}, "jump.continuous"),
        ({"jump": {"jump_penalty": -1}}, "jump.jump_penalty"),
        ({"jump": {"extra": 1}}, "jump has unknown keys"),
        ({"strategies": {"market": {"name": "buy_and_hold"}}}, "strategies key"),
        ({"strategies": {"x": {"name": "buy_and_hold"}}}, "strategies.x.allow"),
        ({"strategies": {"trend": {"name": "nope"}}}, "strategies.trend.name"),
        ({"strategies": {"trend": {"name": "buy_and_hold", "allow": ["zz"]}}}, "allow"),
        (
            {"strategies": {"trend": {"name": "buy_and_hold", "sizes": {"trend_quiet": 1}}}},
            "strategies.trend.sizes",
        ),
        ({"strategies": {"trend": {"name": "buy_and_hold", "adapt": {"zz": {}}}}}, "adapt"),
        ({"strategies": {"trend": {"name": "sma_crossover", "params": {"zz": 1}}}}, "strategies"),
        ({"trades": {}}, "trades requires"),
        ({"validation": {"indicator": "efficiency_ratio:10"}}, "first_is_end"),
        (
            {
                "validation": {
                    "indicator": "efficiency_ratio:10",
                    "first_is_end": "2019-06-01T00:00:00Z",
                    "strategy": "nope",
                }
            },
            "validation.strategy",
        ),
        (
            {
                "validation": {
                    "indicator": "efficiency_ratio:10",
                    "first_is_end": "2019-06-01T00:00:00Z",
                    "qs": [0, 2],
                }
            },
            "validation.qs",
        ),
        (
            {
                "validation": {
                    "indicator": "nope:10",
                    "first_is_end": "2019-06-01T00:00:00Z",
                }
            },
            "validation.indicator",
        ),
        (
            {
                "validation": {
                    "indicator": "efficiency_ratio:10",
                    "first_is_end": "2019-06-01",
                }
            },
            "first_is_end",
        ),
    ],
)
def test_rejects_invalid_config_naming_the_field(changes: dict[str, Any], field: str) -> None:
    with pytest.raises(LabConfigError, match=field):
        run_regime_study(cfg(**changes))


def test_rejects_non_object_config_and_missing_data() -> None:
    with pytest.raises(LabConfigError, match="config"):
        run_regime_study([])  # type: ignore[arg-type]
    with pytest.raises(LabConfigError, match="data"):
        run_regime_study({"spec": SPEC})


def test_trades_options_are_validated() -> None:
    base = {"trend": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}}}
    for trades, field in [
        ({"bins": 1}, "trades.bins"),
        ({"heatmap": ["a", "b"]}, "trades.heatmap"),
        ({"indicators": {"bad name": "adx:10"}}, "trades.indicators"),
        ({"risk": "nope"}, "trades"),
        ({"indicators": {"x": "nope:3"}}, "trades"),
    ]:
        with pytest.raises(LabConfigError, match=field):
            run_regime_study(cfg(strategies=base, trades=trades))


def test_accepts_minimal_config_and_defaults() -> None:
    result = run_regime_study(cfg())
    assert isinstance(result, RegimeStudy)
    assert set(result.tables) >= {
        "acf",
        "indicators",
        "indicator_lags",
        "indicator_correlation",
        "regimes",
        "regime_share",
        "persistence_transition",
        "persistence_durations",
        "persistence_spells",
        "whipsaw",
        "regime_performance",
        "lookahead",
        "lookahead_labels",
    }
    assert not {"hmm", "uses_returns", "trade_binned", "threshold_curve", "snooping"} & set(
        result.tables
    )
    assert result.summary["spec"]["shift"] == 1
    assert {"hmm", "uses", "trades", "validation"}.isdisjoint(result.summary)
    validate_payload(result.payload)
    assert result.payload["kind"] == "regime"
    json.dumps(result.summary, allow_nan=False)
    json.dumps(result.payload, allow_nan=False)


def test_acf_can_be_disabled() -> None:
    result = run_regime_study(cfg(acf=None))
    assert "acf" not in result.tables and "acf" not in result.payload


# --------------------------------------------------------------------------- sections


def test_acf_section_shows_volatility_clustering(study: RegimeStudy) -> None:
    table = study.tables["acf"]
    assert table.columns == ("series", "lag", "acf", "lower", "upper", "q_stat", "p_value")
    assert set(table["series"]) == {"returns", "abs_returns"}
    assert len(table) == 20
    assert study.summary["acf"]["whole_sample"] is True
    assert study.summary["acf"]["abs_returns"]["lags_outside_band"] >= 0


def test_acf_of_absolute_returns_shows_volatility_clustering() -> None:
    config = cfg(data=DEMO_REGIME_STUDY["data"], acf={"nlags": 40})
    acf = run_regime_study(config).summary["acf"]
    assert acf["abs_returns"]["lag1"] > acf["returns"]["lag1"] + 0.05
    assert acf["abs_returns"]["ljung_box_p"] < 0.001 < acf["returns"]["ljung_box_p"]


def test_indicator_tables(study: RegimeStudy) -> None:
    ind = study.tables["indicators"]
    names = FULL["indicators"]
    ordered = ["realized_vol", "efficiency_ratio", "atr_pct", "adx", "hurst"]  # spec axes first
    assert ind.columns == ("ts", *[c for n in ordered for c in (n, f"{n}_pct")])
    assert len(ind) == 700
    assert all(v is None or 0.0 <= v <= 1.0 for n in names for v in ind[f"{n}_pct"])
    lags = {r["indicator"]: r for r in study.tables["indicator_lags"].rows()}
    assert lags["atr_pct"]["kind"] == "wilder" and lags["hurst"]["window"] == 32
    assert lags["realized_vol"]["lag"] == pytest.approx(4.5 + 2 + 1)
    corr = study.tables["indicator_correlation"]
    assert len(corr) == len(names) ** 2
    diagonal = [r["pearson"] for r in corr.rows() if r["a"] == r["b"]]
    assert all(v == pytest.approx(1.0) for v in diagonal)


def test_regime_whipsaw_and_persistence(study: RegimeStudy) -> None:
    regimes = study.tables["regimes"]
    assert "regime_single_threshold" in regimes.columns
    assert {x for x in regimes["regime"] if x is not None} <= set(REGIME_LABELS)
    whip = {r["variant"]: r for r in study.tables["whipsaw"].rows()}
    assert whip["single_threshold"]["n_switches"] > whip["hysteresis"]["n_switches"]
    assert study.summary["regimes"]["whipsaw_ratio"] > 1
    assert whip["hysteresis"]["mean_spell"] > whip["single_threshold"]["mean_spell"]
    shares = study.tables["regime_share"]
    assert sum(shares["share"]) == pytest.approx(1.0)
    transition = study.tables["persistence_transition"]
    assert transition.columns == ("from", "to", "prob", "count")
    assert study.tables["persistence_spells"].columns == ("regime", "start", "end", "length")
    assert 0.0 <= study.summary["regimes"]["share_spells_shorter_than_lag"] <= 1.0
    assert study.summary["regimes"]["decision_lag_bars"] > 0


def test_hmm_tables_and_training_window(study: RegimeStudy) -> None:
    hmm = study.tables["hmm"]
    assert hmm.columns == ("ts", "state", "p_state_0", "p_state_1")
    pairs = zip(hmm["p_state_0"], hmm["p_state_1"], strict=True)
    assert all(abs(a + b - 1.0) < 1e-9 for a, b in pairs)
    assert study.tables["hmm_smoothed"].columns == hmm.columns
    assert study.tables["hmm_params"].columns[0] == "state"
    assert len(study.tables["hmm_transition"]) == 4
    assert study.summary["hmm"]["parameters_in_sample"] is False
    assert study.summary["hmm"]["train_end"].startswith("2019-10-01")


def test_hmm_without_train_end_warns_in_sample() -> None:
    config = cfg(hmm={"n_states": 2})
    result = run_regime_study(config)
    assert result.summary["hmm"]["parameters_in_sample"] is True
    assert any("in-sample" in w for w in result.summary["warnings"])


def test_jump_model_tables_and_payload(study: RegimeStudy) -> None:
    jump = study.tables["jump"]
    assert jump.columns == ("ts", "ret", "state", "p_state_0", "p_state_1")
    assert study.tables["jump_insample"].columns == jump.columns
    assert len(study.tables["jump_transition"]) == 4
    states = study.tables["jump_states"]
    assert list(states["state"]) == [0, 1] and states["vol"][0] <= states["vol"][1]
    js = study.summary["jump"]
    assert js["parameters_in_sample"] is False and js["train_end"].startswith("2019-10-01")
    assert 0.5 < js["label_agreement"] <= 1.0
    payload = study.payload["jump"]
    assert len(payload["online"]) == 2 and len(payload["online"][0]) == len(payload["t"])
    assert len(payload["transition"]) == 2
    validate_payload(study.payload)


def test_jump_without_train_end_warns_in_sample() -> None:
    result = run_regime_study(cfg(jump={"jump_penalty": 10}))
    assert result.summary["jump"]["parameters_in_sample"] is True
    assert any("jump.train_end" in w for w in result.summary["warnings"])


def test_performance_and_four_uses(study: RegimeStudy) -> None:
    perf = study.tables["regime_performance"]
    assert set(perf["subject"]) == {"market", "trend", "reversion"}
    assert perf.columns[:3] == ("subject", "regime", "bars")
    uses = study.tables["uses_summary"]
    assert set(uses["use"]) == {
        "base",
        "filter",
        "size",
        "adapt",
        "allocation_static",
        "allocation_regime",
    }
    rows = {r["key"]: r for r in uses.rows()}
    assert rows["trend_filter"]["exposure"] <= rows["trend_base"]["exposure"] + 1e-12
    assert rows["trend_size"]["exposure"] <= rows["trend_base"]["exposure"] + 1e-12
    assert "reversion_adapt" not in rows
    returns = study.tables["uses_returns"]
    assert len(returns) == 700 and returns.columns[0] == "ts"
    # the first bar has no regime lagged into it: filtered return is exactly zero
    assert returns["trend_filter"][0] == 0.0 and returns["trend_size"][0] == 0.0


def test_lookahead_section_is_labelled(study: RegimeStudy) -> None:
    table = study.tables["lookahead"]
    assert table.columns == (
        "strategy",
        "variant",
        "label",
        "look_ahead",
        "sharpe",
        "ann_return",
        "active_share",
        "sharpe_vs_causal",
    )
    flags = {(r["strategy"], r["variant"]): r["look_ahead"] for r in table.rows()}
    for strategy in ("market", "trend", "reversion"):
        assert flags[(strategy, "rule_causal")] is False
        assert flags[(strategy, "hmm_filtered")] is False
        assert flags[(strategy, "jump_online")] is False
        for variant in ("rule_full_sample", "rule_same_bar", "hmm_smoothed", "jump_insample"):
            assert flags[(strategy, variant)] is True
    deltas = [r["sharpe_vs_causal"] for r in table.rows() if not r["look_ahead"]]
    assert all(d is None for d in deltas)
    assert study.summary["lookahead"]["look_ahead"] is True
    assert "look-ahead" in study.summary["lookahead"]["note"].lower()
    assert any("look-ahead" in w.lower() for w in study.payload["warnings"])
    labels = study.tables["lookahead_labels"]
    assert labels.columns == ("ts", "regime_causal", "regime_full_sample")
    assert 0.0 < study.summary["lookahead"]["label_agreement"] < 1.0
    assert study.payload["lookahead"]["look_ahead"].count(True) == 12


def test_trade_tables(study: RegimeStudy) -> None:
    trades = study.tables["trades_trend"]
    assert {"r_multiple", "mae_r", "mfe_r", "er_entry", "vol_entry", "regime_entry"} <= set(
        trades.columns
    )
    assert {x for x in trades["regime_entry"] if x} <= set(REGIME_LABELS)
    binned = study.tables["trade_binned"]
    assert binned.columns == (
        "strategy",
        "indicator",
        "bin",
        "lo",
        "hi",
        "n",
        "mean",
        "ci_low",
        "ci_high",
        "p_value",
        "significant_bh",
    )
    assert set(binned["indicator"]) == {"er", "vol"}
    assert study.tables["trade_correlation"].columns[:3] == ("strategy", "indicator", "pearson")
    heat = study.tables["trade_heatmap"]
    assert {"x_bin", "y_bin", "mean"} <= set(heat.columns)
    assert study.tables["trade_mae_mfe"].columns[:3] == ("strategy", "regime", "trades")
    assert study.tables["snooping"]["raw_any_rate"][0] >= study.tables["snooping"]["bh_any_rate"][0]
    assert set(study.summary["trades"]) == {"trend", "reversion"}


def test_validation_tables_and_holdout(study: RegimeStudy) -> None:
    assert study.tables["threshold_curve"].columns == ("sign", "q", "sharpe", "smoothed")
    folds = study.tables["walk_forward_folds"]
    assert len(folds) >= 2
    assert folds.columns[:5] == ("fold", "is_start", "is_end", "oos_start", "oos_end")
    holdout_start = _timestamp("2020-07-01T00:00:00Z", "x")
    assert all(end < holdout_start for end in folds["oos_end"])
    oos = study.tables["walk_forward_oos"]
    assert oos.columns == ("ts", "filtered_return", "unfiltered_return", "position")
    in_range = [
        t for t in study.tables["regimes"]["ts"] if folds["oos_start"][0] <= t < holdout_start
    ]
    assert len(oos) == len(in_range)
    assert len(study.tables["random_benchmark"]) == 40
    random = study.summary["validation"]["random"]
    assert random["basis"] == "walk_forward_oos" and 0.0 < random["p_value"] <= 1.0
    assert study.tables["threshold_stability"].columns[0] == "q_mean"
    holdout = study.tables["holdout"]
    assert holdout["already_evaluated"][0] is False
    assert study.summary["validation"]["holdout"]["n_bars"] > 0


def test_random_filters_are_applied_to_the_unfiltered_returns() -> None:
    # Constant returns: any mask with the real filter's number of in-market bars earns exactly
    # the real filter's Sharpe, so every random filter must tie with it.  Applied to the
    # already filtered returns, random masks only earn where the real filter was in.
    from vietquant.regimes import RegimeSpec
    from vietquant.regimes.study.common import _single, _Subject
    from vietquant.regimes.study.validation import _validation_section

    loaded = load_data({"synthetic": {"symbols": ["IDX"], "periods": 700, "seed": 5}})
    single = _single(loaded.data, "IDX")
    stamps, _ = single.series("IDX", "close")
    ts = [from_ns(t) for t in stamps]
    subject = _Subject("const", [None] + [2.0**-10] * (len(ts) - 1), [1.0] * len(ts), [], {})
    vcfg = {
        "indicator": "efficiency_ratio:10",
        "percentile_window": 80,
        "qs": [0.5],
        "first_is_end": _timestamp("2019-08-01T00:00:00Z", "x"),
        "step": 100,
        "holdout_start": None,
        "strategy": None,
        "random": {"n": 40, "preserve": "spells"},
        "hysteresis": 0.05,
        "min_duration": 3,
    }
    tables, summary, _ = _validation_section(vcfg, single, "IDX", RegimeSpec(), subject, ts, 3, 252)
    real = summary["random"]["real_sharpe"]
    assert 0.2 < summary["random"]["real_exposure"] < 0.8
    assert all(s == pytest.approx(real, rel=1e-12) for s in tables["random_benchmark"]["sharpe"])
    assert summary["random"]["p_value"] > 0.5  # (1 + ties) / (n + 1): no evidence of skill


def test_holdout_is_evaluated_once_per_process() -> None:
    first = run_regime_study(copy.deepcopy(FULL))
    again = run_regime_study(copy.deepcopy(FULL))
    assert first.summary["validation"]["holdout"]["already_evaluated"] is False
    assert again.summary["validation"]["holdout"]["already_evaluated"] is True
    assert (
        again.summary["validation"]["holdout"]["sharpe"]
        == first.summary["validation"]["holdout"]["sharpe"]
    )
    other = copy.deepcopy(FULL)
    other["validation"]["qs"] = [0.9]
    other["validation"]["hysteresis"] = 0.1
    with pytest.raises(LabConfigError, match="holdout"):
        run_regime_study(other)


def test_validation_requires_oos_room() -> None:
    config = copy.deepcopy(FULL)
    config["validation"]["first_is_end"] = "2019-01-10T00:00:00Z"
    with pytest.raises(LabConfigError, match="validation"):
        run_regime_study(config)


def test_study_is_deterministic() -> None:
    a = run_regime_study(copy.deepcopy(FULL))
    validation._USED.clear()
    b = run_regime_study(copy.deepcopy(FULL))
    assert a.summary["regimes"] == b.summary["regimes"]
    assert a.tables["regimes"] == b.tables["regimes"]
    assert a.tables["random_benchmark"] == b.tables["random_benchmark"]
    assert a.summary["trades"] == b.summary["trades"]


def test_payload_validates_and_renders(study: RegimeStudy) -> None:
    validate_payload(study.payload)
    html = render_dashboard(study.payload)
    assert '"kind":"regime"' in html
    assert {"price", "indicators", "acf", "persistence", "whipsaw", "performance", "uses"} <= set(
        study.payload
    )
    assert {"lookahead", "hmm", "trades", "snooping", "validation"} <= set(study.payload)


# --------------------------------------------------------------------------- causality


def _perturbed_csv(tmp_path: Path, cut: int) -> tuple[Path, Path]:
    bars = load_data(copy.deepcopy(FULL["data"])).data
    rows = [bars.bar("IDX", t) for t in bars.series("IDX", "close")[0]]
    shocked = []
    for i, bar in enumerate(rows):
        if i <= cut:
            shocked.append(bar)
            continue
        factor = Decimal(1) + Decimal(i % 7) / Decimal(25)
        shocked.append(
            replace(
                bar,
                open=bar.open * factor,
                high=bar.high * factor,
                low=bar.low * factor,
                close=bar.close * factor,
            )
        )
    paths = (tmp_path / "plain.csv", tmp_path / "shocked.csv")
    for path, series in zip(paths, (rows, shocked), strict=True):
        with path.open("w", newline="") as stream:
            write_bars_csv(series, stream)
    return paths


def test_causal_sections_ignore_the_future(tmp_path: Path) -> None:
    cut = 500
    plain, shocked = _perturbed_csv(tmp_path, cut)
    config = {
        "data": {"csv": "x.csv"},
        "symbol": "IDX",
        "spec": SPEC,
        "indicators": ["realized_vol", "garch", "efficiency_ratio", "adx"],
        "hmm": {"n_states": 2, "train_end": "2019-10-01T00:00:00Z"},
        "strategies": {"trend": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}}},
    }
    out = []
    for path in (plain, shocked):
        local = tmp_path / path.stem
        local.mkdir()
        (local / "x.csv").write_bytes(path.read_bytes())
        out.append(run_regime_study(config, base_dir=local))
    a, b = out
    cut_ts = a.tables["regimes"]["ts"][cut]
    for name in ("indicators", "regimes", "hmm", "uses_returns"):
        left, right = a.tables[name], b.tables[name]
        assert left.columns == right.columns
        # rows known at or before the last unperturbed close (hmm rows start after warm-up)
        rows_a = [r for r in left.rows() if r["ts"] <= cut_ts]
        rows_b = [r for r in right.rows() if r["ts"] <= cut_ts]
        assert rows_a and rows_a == rows_b, name
    assert a.tables["regimes"] != b.tables["regimes"]
    # whole-sample / look-ahead sections do change before the cut-off
    assert a.tables["acf"] != b.tables["acf"]
    labels_a, labels_b = a.tables["lookahead_labels"], b.tables["lookahead_labels"]
    assert list(labels_a["regime_causal"])[: cut + 1] == list(labels_b["regime_causal"])[: cut + 1]
    assert list(labels_a["regime_full_sample"])[:cut] != list(labels_b["regime_full_sample"])[:cut]
    smooth_a, smooth_b = a.tables["hmm_smoothed"], b.tables["hmm_smoothed"]
    assert list(smooth_a["p_state_0"])[:cut] != list(smooth_b["p_state_0"])[:cut]


def test_demo_config_matches_example_file() -> None:
    example = json.loads((ROOT / "examples" / "lab" / "regime_study.json").read_text())
    assert example == DEMO_REGIME_STUDY
