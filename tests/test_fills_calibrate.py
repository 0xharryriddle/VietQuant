"""Impact calibration recovers the coefficients that generated synthetic fills."""

from __future__ import annotations

import argparse
import json
import math
import random
from decimal import Decimal

import pytest

from vietquant.backtest.calibrate import (
    build_observations,
    calibrate_impact,
    fit_almgren_chriss,
    fit_sqrt_impact,
)
from vietquant.cli.calibrate import add_calibrate_parser, run_calibrate
from vietquant.core.domain import NS_PER_DAY, Bar, from_ns

D = Decimal
PARKINSON = 2 * math.sqrt(math.log(2))


def synthetic(n, price_of, seed=1):
    """``n`` one-fill days: random range, volume and order size; ``price_of(ref, side, sigma,
    share, volume)`` gives the fill price."""
    rng = random.Random(seed)
    bars, fills = [], []
    for i in range(n):
        ref = 100.0 * (1 + 0.1 * rng.random())
        low = ref * (1 - 0.02 - 0.03 * rng.random())
        high = ref * (1 + 0.02 + 0.03 * rng.random())
        volume = rng.randint(50_000, 500_000)
        ts = (i + 1) * NS_PER_DAY
        bars.append(
            Bar("A", ts, D(repr(ref)), D(repr(high)), D(repr(low)), D(repr(ref)), D(volume))
        )
        sigma = math.log(float(D(repr(high))) / float(D(repr(low)))) / PARKINSON
        share = rng.uniform(0.002, 0.3)
        side = rng.choice((1, -1))
        qty = max(1, int(share * volume))
        price = price_of(float(D(repr(ref))), side, sigma, qty / volume, volume)
        fills.append(
            {
                "symbol": "A",
                "ts_ns": ts,
                "side": "buy" if side > 0 else "sell",
                "quantity": qty,
                "price": price,
                "liquidity": "taker",
            }
        )
    return bars, fills


def test_sqrt_impact_recovers_the_coefficient_without_noise():
    c = 0.37
    bars, fills = synthetic(
        200, lambda ref, side, sigma, share, v: ref * (1 + side * c * sigma * math.sqrt(share))
    )
    fit = calibrate_impact(fills, bars, model="sqrt_impact")
    assert fit.params["coefficient"] == pytest.approx(c, rel=1e-9)
    assert fit.n == 200 and fit.r2 == pytest.approx(1.0, abs=1e-12)
    assert fit.stderr["coefficient"] < 1e-9


def test_sqrt_impact_is_consistent_under_noise():
    c, noise = 0.25, 0.0004
    rng = random.Random(9)
    bars, fills = synthetic(
        3000,
        lambda ref, side, sigma, share, v: (
            ref * (1 + side * c * sigma * math.sqrt(share) + rng.gauss(0, noise))
        ),
    )
    fit = calibrate_impact(fills, bars)
    se = fit.stderr["coefficient"]
    assert abs(fit.params["coefficient"] - c) < 4 * se
    assert 0 < se < 0.02
    assert 0.0 < fit.r2 < 1.0
    assert fit.rmse == pytest.approx(noise, rel=0.15)


def test_almgren_chriss_recovers_eta_gamma_and_beta():
    eta, gamma, beta, delta, shares_out = 0.2, 0.5, 0.6, 0.25, 2_000_000.0

    def price(ref, side, sigma, share, volume):
        temp = eta * sigma * share**beta
        perm = gamma * sigma * share * (shares_out / volume) ** delta
        return ref * (1 + side * (temp + 0.5 * perm))

    bars, fills = synthetic(400, price)
    fit = fit_almgren_chriss(build_observations(fills, bars)[0], shares_out=shares_out)
    assert fit.params["beta"] == pytest.approx(0.6)
    assert fit.params["eta"] == pytest.approx(eta, rel=1e-6)
    assert fit.params["gamma"] == pytest.approx(gamma, rel=1e-6)
    assert fit.slippage_config()["model"] == "almgren_chriss"


def test_prev_close_reference_and_skips():
    bars = [
        Bar("A", NS_PER_DAY, D(100), D(103), D(99), D(102), D(1000)),
        Bar("A", 2 * NS_PER_DAY, D(104), D(106), D(103), D(105), D(1000)),
    ]
    fills = [
        {"symbol": "A", "ts_ns": 2 * NS_PER_DAY, "side": "buy", "quantity": 10, "price": 104.5},
        {
            "symbol": "A",
            "ts_ns": NS_PER_DAY,
            "side": "buy",
            "quantity": 10,
            "price": 101,
        },  # no prev bar
        {"symbol": "A", "ts_ns": 5, "side": "buy", "quantity": 10, "price": 101},  # no bar then
        {
            "symbol": "A",
            "ts_ns": 2 * NS_PER_DAY,
            "side": "sell",
            "quantity": 10,
            "price": 104,
            "liquidity": "maker",
        },
        {"symbol": "B", "ts_ns": 2 * NS_PER_DAY, "side": "buy", "quantity": 10, "price": 104},
    ]
    observations, skipped = build_observations(fills, bars, reference="prev_close")
    assert len(observations) == 1 and skipped == 4
    obs = observations[0]
    assert obs.reference == 102.0
    assert obs.slippage == pytest.approx(104.5 / 102 - 1)
    assert obs.participation == pytest.approx(0.01)
    sell_first = build_observations(fills, bars, reference="open", taker_only=False)[0]
    assert {o.side for o in sell_first} == {1, -1}
    assert [o.slippage for o in sell_first if o.side == -1] == [pytest.approx(-(104 / 104 - 1))]


def test_calibration_rejects_degenerate_input():
    with pytest.raises(ValueError, match="at least 2"):
        fit_sqrt_impact([])
    with pytest.raises(ValueError, match="at least 3"):
        fit_almgren_chriss([])
    with pytest.raises(ValueError):
        calibrate_impact([], [], model="magic")
    with pytest.raises(ValueError):
        build_observations([], [], reference="vwap")
    bars, fills = synthetic(20, lambda ref, side, sigma, share, v: ref * (1 + side * 0.001))
    with pytest.raises(ValueError, match="collinear"):
        # with a single beta equal to alpha the temporary and permanent regressors are identical
        fit_almgren_chriss(build_observations(fills, bars)[0], betas=[1.0], alpha=1.0)


# -- CLI --------------------------------------------------------------------------------


def _write_inputs(tmp_path):
    c = 0.3
    bars, fills = synthetic(
        60, lambda ref, side, sigma, share, v: ref * (1 + side * c * sigma * math.sqrt(share))
    )
    bars_path = tmp_path / "bars.csv"
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    rows += [
        f"A,{from_ns(b.ts_ns).isoformat()},{b.open},{b.high},{b.low},{b.close},{b.volume}"
        for b in bars
    ]
    bars_path.write_text("\n".join(rows) + "\n")
    fills_path = tmp_path / "fills.csv"
    lines = ["order_id,ts,symbol,side,quantity,price,fee,liquidity"]
    lines += [
        f"{i},{from_ns(f['ts_ns']).isoformat()},A,{f['side']},{f['quantity']},{f['price']!r},0,taker"
        for i, f in enumerate(fills)
    ]
    fills_path.write_text("\n".join(lines) + "\n")
    return fills_path, bars_path, c


def _args(argv):
    parser = argparse.ArgumentParser()
    add_calibrate_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(argv)


def test_cli_fits_from_csv_files_and_prints_json(tmp_path, capsys):
    fills, bars, c = _write_inputs(tmp_path)
    args = _args(["calibrate", "impact", "--fills", str(fills), "--bars", str(bars), "--json"])
    assert run_calibrate(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["model"] == "sqrt_impact" and out["n"] == 60
    assert out["params"]["coefficient"] == pytest.approx(c, rel=1e-6)
    # JSON fills work too, and the text report names the config to paste
    as_json = tmp_path / "fills.json"
    rows = [
        dict(
            zip(
                ("order_id", "ts", "symbol", "side", "quantity", "price", "fee", "liquidity"),
                line.split(","),
                strict=True,
            )
        )
        for line in fills.read_text().splitlines()[1:]
    ]
    as_json.write_text(json.dumps({"fills": rows}))
    args = _args(["calibrate", "impact", "--fills", str(as_json), "--bars", str(bars)])
    assert run_calibrate(args) == 0
    assert '"model": "sqrt_impact"' in capsys.readouterr().out


def test_cli_rejects_bad_input(tmp_path, capsys):
    fills, bars, _ = _write_inputs(tmp_path)
    missing = _args(
        ["calibrate", "impact", "--fills", str(tmp_path / "no.csv"), "--bars", str(bars)]
    )
    assert run_calibrate(missing) == 2
    broken = tmp_path / "broken.json"
    broken.write_text('{"fills": 3}')
    args = _args(["calibrate", "impact", "--fills", str(broken), "--bars", str(bars)])
    assert run_calibrate(args) == 2
    empty = tmp_path / "empty.csv"
    empty.write_text("order_id,ts,symbol,side,quantity,price\n")
    args = _args(["calibrate", "impact", "--fills", str(empty), "--bars", str(bars)])
    assert run_calibrate(args) == 2
    assert "vietquant: error" in capsys.readouterr().err
