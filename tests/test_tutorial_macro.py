"""Tutorial 27 (docs/tutorials/27-world-macro-data.md): the offline part and the numbers it quotes.

Builds the synthetic store of ``examples/macro/make_store.py`` and runs the example configs and
scripts the tutorial runs.  No network.  The live section of the tutorial is not tested.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from vietquant.cli.main import main
from vietquant.lab import run_backtest_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "macro"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"tutorial27_{name}", EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    from vietquant.macro import provider

    registered = dict(provider._CUSTOM)
    target = tmp_path_factory.mktemp("vq27")
    _load("make_store").build(target)
    yield target
    provider._CUSTOM.clear()
    provider._CUSTOM.update(registered)


def run_cli(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    capsys.readouterr()
    assert main(list(argv)) == 0
    return capsys.readouterr().out


def lab(out_dir: Path, name: str) -> dict:
    spec = json.loads((out_dir / name).read_text(encoding="utf-8"))
    return run_backtest_config(spec, base_dir=out_dir).summary


def test_make_store_writes_store_bars_and_configs(out_dir: Path) -> None:
    names = {p.name for p in out_dir.iterdir()}
    assert {"macro.sqlite", "bars.csv", "gate_pmi.json", "gate_pmi_strict.json"} <= names
    assert (out_dir / "bars.csv").read_text().count("\n") == 2 * 305 + 1


def test_revision_is_invisible_before_its_available_at(
    out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(out_dir / "macro.sqlite")
    before = run_cli(
        capsys, "macro", "show", "demo:VN_CPI_YOY", "--store", store, "--as-of", "2026-05-01"
    )
    after = run_cli(
        capsys, "macro", "show", "demo:VN_CPI_YOY", "--store", store, "--as-of", "2026-06-10"
    )
    assert "2026-03  1.98   2026-04-06T00:00:00Z  vintage" in before
    assert "1.53" not in before
    assert "2026-03  1.53   2026-06-05T00:00:00Z  vintage  2026-06" in after
    assert "1.98" not in after
    both = run_cli(capsys, "macro", "revisions", "demo:VN_CPI_YOY", "2026-03", "--store", store)
    assert "1.98" in both and "1.53" in both


def test_strict_ignores_estimated_rows(out_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = str(out_dir / "macro.sqlite")
    args = ("macro", "show", "demo:VN_PMI", "--store", store, "--as-of", "2026-06-10")
    assert "2026-05  53.25  2026-06-04T00:00:00Z  estimated" in run_cli(capsys, *args)
    assert "2026-05" not in run_cli(capsys, *args, "--strict")


def test_macro_filter_with_and_without_strict(out_dir: Path) -> None:
    loose = lab(out_dir, "gate_pmi.json")
    assert loose["fills"] == 20
    assert round(loose["performance"]["total_return"], 4) == 0.1882
    assert round(loose["performance"]["sharpe"], 3) == 1.675
    pmi = loose["macro_coverage"]["series"]["pmi"]
    assert (pmi["lookups"], pmi["missing"], pmi["estimated"], pmi["strict"]) == (305, 0, 305, False)
    assert any(
        w.startswith("macro: 305 of 305 lookups used estimated rows") for w in loose["warnings"]
    )

    strict = lab(out_dir, "gate_pmi_strict.json")
    assert strict["fills"] == 0 and strict["performance"]["total_return"] == 0.0
    pmi = strict["macro_coverage"]["series"]["pmi"]
    assert (pmi["lookups"], pmi["missing"], pmi["estimated"], pmi["strict"]) == (305, 305, 0, True)
    assert not any(w.startswith("macro:") for w in strict["warnings"])


def test_risk_free_series_and_report_currency(out_dir: Path) -> None:
    summary = lab(out_dir, "gate_pmi_usd.json")
    rf = summary["risk_free"]
    assert (rf["series"], rf["periods"], rf["missing"], rf["estimated"]) == (
        "demo:POLICY_RATE",
        304,
        0,
        0,
    )
    assert round(rf["mean_annual_rate"], 4) == 0.0446
    assert round(summary["performance"]["sharpe"], 3) == 1.166  # 1.675 over a zero rate
    usd = summary["report_currency"]
    assert (usd["currency"], usd["base_currency"], usd["quote"]) == ("USD", "VND", "VND per USD")
    assert round(usd["total_return_base"], 4) == 0.1882
    assert round(usd["total_return"], 4) == 0.1427
    assert round(usd["fx_effect"], 4) == -0.0383
    assert usd["estimated_rates"] == 0


def test_quadrant_label_counts(out_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    _load("quadrants").main(str(out_dir / "macro.sqlite"))
    text = capsys.readouterr().out
    assert "instants 35  labelled 23  unlabelled 12" in text
    for line in ("goldilocks    7", "reflation     5", "stagflation   6", "deflation     5"):
        assert line in text
    assert "2026-11-10  pmi  49.82  cpi  3.83  stagflation" in text
