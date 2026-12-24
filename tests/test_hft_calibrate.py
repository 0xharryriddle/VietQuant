"""Calibration from recordings: latency quantiles, queue model recovery, fees, the CLI.

Ground truth comes from the engine itself: a market-by-order tape whose cancellations follow a
known law, and "real" orders written by a simulation with a known queue model, latency and fees.
"""

from __future__ import annotations

import argparse
import json
import random
from decimal import Decimal

import pytest
from hft_calib_support import (
    ASSET,
    FEES,
    INSTRUMENT,
    LATENCY,
    SEC,
    real_orders,
    simulate,
    world,
)

from vietquant import diagnostics as diag
from vietquant.cli.hft_calib import HANDLERS, add_hft_calib_parsers
from vietquant.core.domain import Side
from vietquant.hft import HftAsset, HftBacktest, IntpOrderLatency
from vietquant.hft import fees as hf
from vietquant.hft.calibrate import (
    LatencyStats,
    calibrate,
    feed_latency,
    fit_fees,
    fit_latency,
    fit_queue,
    infer_asset,
    l2_from_l3,
    load_calibration,
    order_latency,
    probe_intents,
    quantile,
    synthetic_queue_tape,
)
from vietquant.hft.data import events_from_runtime, runtime_from_events
from vietquant.hft.divergence import diverge
from vietquant.runtime import events as rt
from vietquant.runtime.recorder import JsonlSink

D = Decimal
TRUE_QUEUE = {"model": "prob", "fn": "power", "n": 2.0}


# ---- latency -----------------------------------------------------------------------------------


def test_quantiles_are_linear_interpolation_and_stats_exact() -> None:
    xs = list(range(1, 101))
    assert quantile(xs, 0.0) == 1 and quantile(xs, 1.0) == 100
    assert quantile(xs, 0.5) == 50.5 and quantile(xs, 0.99) == pytest.approx(99.01)
    st = LatencyStats.from_samples([-5, 10, 20, 30, 1000])
    assert (st.n, st.min, st.max, st.q50, st.negative) == (5, -5, 1000, 20, 1)
    with pytest.raises(ValueError):
        quantile([], 0.5)
    with pytest.raises(ValueError):
        LatencyStats.from_samples([])


def _market(inst: str, n: int, lag: int, *, kind: str = "trade", seed: int = 0):
    rng = random.Random(seed)
    out = []
    for k in range(n):
        ts = 1_000_000_000 + k * 1_000_000
        jitter = rng.randint(0, 200_000)
        if kind == "trade":
            out.append(
                rt.TradeTick(
                    ts_event=ts,
                    ts_init=ts + lag + jitter,
                    instrument=inst,
                    price=D(100),
                    size=D(1),
                )
            )
        else:
            out.append(
                rt.QuoteTick(
                    ts_event=ts,
                    ts_init=ts + lag + jitter,
                    instrument=inst,
                    bid=D(99),
                    bid_size=D(1),
                    ask=D(101),
                    ask_size=D(1),
                )
            )
    return out


def test_feed_latency_by_instrument_kind_and_venue() -> None:
    events = [
        *_market("BINANCE_USDM:BTCUSDT", 2000, 3_000_000),
        *_market("BINANCE_USDM:BTCUSDT", 500, 1_000_000, kind="quote", seed=1),
        *_market("HYPERLIQUID:BTC", 1000, 9_000_000, seed=2),
    ]
    st = feed_latency(events)
    btc = st["BINANCE_USDM:BTCUSDT/trade"]
    assert btc.n == 2000 and 3_000_000 <= btc.min and btc.max <= 3_200_000
    assert btc.q50 == pytest.approx(3_100_000, abs=15_000)  # uniform jitter on [0, 200 us]
    assert btc.q99 == pytest.approx(3_198_000, abs=10_000)
    assert st["BINANCE_USDM:BTCUSDT/quote"].q50 == pytest.approx(1_100_000, abs=20_000)
    assert st["BINANCE_USDM:BTCUSDT"].n == 2500 and st["BINANCE_USDM"].n == 2500
    assert st["HYPERLIQUID:BTC"].q50 == pytest.approx(9_100_000, abs=20_000)
    # clock skew shows up as negative latency instead of vanishing
    skew = feed_latency(_market("X:Y", 100, -500_000))
    assert skew["X:Y"].negative == 100 and skew["X:Y"].max < 0


def test_order_latency_recovers_the_recording_latency_and_fits_a_model() -> None:
    w = world(seed=2, n_events=30_000)
    recording, orders = real_orders(w, queue="risk_averse")
    ol = order_latency(recording)
    assert ol is not None and ol.venue_clock
    assert (ol.entry.q50, ol.entry.min, ol.entry.max) == (LATENCY.entry_ns,) * 3
    assert (ol.response.q50, ol.response.min, ol.response.max) == (LATENCY.response_ns,) * 3
    assert ol.round_trip.q99 == LATENCY.entry_ns + LATENCY.response_ns
    assert ol.entry.n == len(orders) and ol.clamped == 0
    fit = fit_latency(ol)
    assert fit.model["model"] == "intp" and len(fit.rows) == len(orders)
    model = fit.build()
    assert isinstance(model, IntpOrderLatency)
    probe = (9 * SEC, None)
    assert model.entry(*probe) == LATENCY.entry_ns
    assert model.response(9 * SEC + LATENCY.entry_ns, None) == LATENCY.response_ns
    few = order_latency(orders[:5])
    const = fit_latency(few)
    assert const.model == {
        "model": "constant",
        "entry_ns": LATENCY.entry_ns,
        "response_ns": LATENCY.response_ns,
    }
    assert const.build().entry(0, None) == LATENCY.entry_ns
    none = fit_latency(None, feed_latency(_market("X:Y", 10, 1_000_000))["X:Y"])
    assert none.model["model"] == "feed" and "assumption" in none.source
    assert order_latency([]) is None


def test_jittered_order_latency_gives_a_valid_monotone_table() -> None:
    rng = random.Random(4)
    events = []
    for k in range(200):
        ts = 10 * SEC + k * 100_000  # 100 us apart, jitter 0..400 us: exchange stamps invert
        entry = 200_000 + rng.randint(0, 400_000)
        resp = 100_000 + rng.randint(0, 100_000)
        common = dict(
            client_order_id=f"o{k}",
            instrument=INSTRUMENT,
            side=Side.BUY,
            quantity=D(1),
            order_type="limit",
            price=D(99),
        )
        events.append(
            rt.OrderEvent(ts_event=ts, ts_init=ts, state=rt.OrderState.SUBMITTED, **common)
        )
        events.append(
            rt.OrderEvent(
                ts_event=ts + entry,
                ts_init=ts + entry + resp,
                state=rt.OrderState.ACCEPTED,
                **common,
            )
        )
    events.sort(key=lambda e: e.ts_init)
    ol = order_latency(events)
    assert ol is not None and ol.entry.n == 200
    assert 200_000 <= ol.entry.min and ol.entry.max <= 600_000
    fit = fit_latency(ol)
    assert fit.monotone_fixes > 0  # the table needs a non-decreasing exchange clock
    assert isinstance(fit.build(), IntpOrderLatency)  # and it validates


def test_infer_asset_recovers_the_price_and_size_grid() -> None:
    grid = HftAsset("SIM", D("0.05"), D("0.001"))
    w = world(seed=1, n_events=3000)
    events = runtime_from_events(w.l2, grid, INSTRUMENT)
    inferred = infer_asset(events, INSTRUMENT)
    assert (inferred.tick_size, inferred.lot_size) == (D("0.05"), D("0.001"))
    with pytest.raises(ValueError, match="no prices"):
        infer_asset([])


# ---- queue model -------------------------------------------------------------------------------


def test_the_market_by_price_projection_keeps_the_same_books() -> None:
    l3 = synthetic_queue_tape(seed=3, n_events=8000, cancel_bias=2.0)
    l2 = l2_from_l3(l3)
    assert synthetic_queue_tape(seed=3, n_events=8000, cancel_bias=2.0) == l3  # seeded
    a = HftBacktest(l3, ASSET, native=False)
    b = HftBacktest(l2, ASSET, native=False)
    for bt in (a, b):
        bt.elapse(10**12)
    assert a.x_depth.bids == b.x_depth.bids and a.x_depth.asks == b.x_depth.asks
    assert a.l_depth.bids == b.l_depth.bids and a.l_depth.asks == b.l_depth.asks
    assert sum(1 for e in l2 if e.kind == 4) > 50  # trades are in the projection


def test_a_runtime_recording_gives_back_the_tape_whatever_the_file_merge_order() -> None:
    w = world(seed=2, n_events=20_000)
    stream = runtime_from_events(w.l2, ASSET, INSTRUMENT)
    assert events_from_runtime(stream, ASSET, instrument=INSTRUMENT) == w.l2
    # the recorder keeps kinds in separate files: at equal stamps the book update may come first
    book_first = sorted(stream, key=lambda e: (e.ts_init, e.kind != "book_delta"))
    assert book_first != stream
    assert events_from_runtime(book_first, ASSET, instrument=INSTRUMENT) == w.l2


def _l3_fit(bias: float):
    l3 = synthetic_queue_tape(seed=11, n_events=60_000, cancel_bias=bias)
    return fit_queue(
        l3,
        ASSET,
        horizon_ns=5 * SEC,
        spacing_ns=SEC,
        offsets=(0, 1, 2),
        max_probes=400,
        refine=False,
    )


def test_queue_fit_prefers_a_probabilistic_model_when_cancellations_are_uniform() -> None:
    """Cancellations uniform over the queue (the idea behind ``Power(1)``): the data want a model
    that lets cancellations advance the queue, neither of the two bounds does."""
    fit = _l3_fit(0.0)
    assert fit.mode == "l3" and fit.identified and fit.probes > 400
    assert fit.spec["model"] == "prob"
    losses = {s.label: s.loss for s in fit.scores}
    bound = min(losses["front"], losses["risk_averse"])
    assert fit.best.loss < bound / 2.5  # far closer to the exact fills than either bound
    assert losses["prob:power(1)"] < bound / 2  # and the uniform-cancellation model is one of them
    assert losses["prob:power(1)"] < 2 * fit.best.loss  # within noise of the winner of the family
    assert losses["prob:power(1)"] < losses["prob:power(0.5)"]


def test_queue_fit_recovers_back_heavy_cancellation_as_the_trade_only_model() -> None:
    fit = _l3_fit(3.0)  # cancellations hit the back: the queue ahead only shrinks by trades
    assert fit.label == "risk_averse" and fit.identified
    losses = {s.label: s.loss for s in fit.scores}
    assert losses["risk_averse"] < losses["front"] / 5
    assert losses["risk_averse"] < losses["prob:power(1)"] / 3
    # the shift with the cancellation law is monotone: uniform favours power(1), back-heavy not
    assert losses["prob:power(1)"] > losses["risk_averse"]


@pytest.fixture(scope="module")
def fills_world():
    return world(seed=2, n_events=25_000)


@pytest.mark.parametrize(
    ("truth", "label"),
    [
        ("front", "front"),
        ("risk_averse", "risk_averse"),
        ({"model": "prob", "fn": "power", "n": 2.0}, "prob:power(2)"),
        ({"model": "prob", "fn": "power", "n": 0.7}, "prob:power(0.7)"),
        ({"model": "prob", "fn": "power2", "n": 2.0}, "prob:power2(2)"),
        ({"model": "prob", "fn": "log"}, "prob:log"),
    ],
)
def test_queue_fit_from_real_fills_recovers_the_model_that_made_them(
    fills_world, truth, label
) -> None:
    w = fills_world
    _, orders = real_orders(w, queue=truth)
    fit = fit_queue(w.l2, ASSET, orders=orders, latency=LATENCY)
    assert fit.mode == "fills" and fit.identified
    assert fit.probes == len([o for o in orders if o.intent.tif != "ioc"])
    assert fit.label == label and fit.equivalent == (label,)
    assert fit.best.loss == 0.0  # it reproduces every recorded fill time
    assert all(s.loss > 0 for s in fit.scores if s.label != label)
    # replaying the orders with the fitted model gives their fills back, bit for bit
    again = simulate(w, queue=fit.spec)
    original = simulate(w, queue=truth)
    assert {c: o.fills for c, o in again.orders.items()} == {
        c: o.fills for c, o in original.orders.items()
    }


def test_queue_fit_refines_an_exponent_that_is_not_on_the_grid(fills_world) -> None:
    w = fills_world
    _, orders = real_orders(w, queue={"model": "prob", "fn": "power", "n": 1.5})
    fit = fit_queue(w.l2, ASSET, orders=orders, latency=LATENCY)
    assert fit.spec["fn"] == "power" and fit.spec["n"] == pytest.approx(1.5, abs=0.1)
    coarse = {s.label: s.loss for s in fit.scores}
    assert (
        fit.best.loss < coarse["prob:power(1.4)"] / 3
        and fit.best.loss < coarse["prob:power(2)"] / 3
    )
    assert fit.best.loss < 0.002  # fills nearly all reproduced
    no_refine = fit_queue(w.l2, ASSET, orders=orders, latency=LATENCY, refine=False)
    assert no_refine.spec["n"] == 1.4 and no_refine.best.loss > fit.best.loss


def test_queue_fit_without_any_observed_outcome_says_it_is_not_identified() -> None:
    w = world(seed=2, n_events=20_000)
    fit = fit_queue(w.l2, ASSET, horizon_ns=4 * SEC, max_probes=100)
    assert fit.mode == "bracket" and not fit.identified
    assert fit.spec == {"model": "risk_averse"} and fit.truth_fill_rate is None
    rates = {s.label: s.fill_rate for s in fit.scores}
    assert rates["front"] >= rates["prob:power(1)"] >= rates["risk_averse"] > 0
    assert "cannot place cancellations" in fit.notes
    with pytest.raises(ValueError, match="no probe orders"):
        fit_queue(w.l2[:20], ASSET)


def test_probe_orders_are_passive_two_sided_and_never_overlap_per_slot() -> None:
    w = world(seed=1, n_events=20_000)
    probes = probe_intents(w.l2, ASSET, horizon_ns=4 * SEC, spacing_ns=4 * SEC, offsets=(0, 2))
    assert {p.side for p in probes} == {1, -1} and all(p.tif == "gtc" for p in probes)
    assert all(p.cancel_ts == p.submit_ts + 4 * SEC for p in probes)
    slots: dict[str, list] = {}
    for p in probes:
        slots.setdefault(p.client_order_id.split(".")[0][0] + p.client_order_id[-1], []).append(p)
    for rows in slots.values():
        rows.sort(key=lambda p: p.submit_ts)
        assert all(b.submit_ts >= a.cancel_ts for a, b in zip(rows, rows[1:], strict=False))


# ---- fees --------------------------------------------------------------------------------------


def test_fee_fit_recovers_maker_taker_bps_and_the_nearest_tier() -> None:
    w = world(seed=2, n_events=30_000)
    _, orders = real_orders(w, queue="risk_averse", fees=hf.fee_model("binance-usdm", 0))
    fit = fit_fees(orders, hf.BINANCE_USDM_USDT, multiplier=D(1))
    assert (fit.maker_bps, fit.taker_bps) == (D(2), D(5))  # Regular tier of the fee page
    assert fit.maker_fills > 20 and fit.taker_fills > 5
    assert fit.nearest_tier == "BINANCE_USDM USDT-margined: Regular" and fit.tier_distance_bps == 0
    _, mixed = real_orders(w, queue="risk_averse", fees=FEES)
    near = fit_fees(mixed, hf.SCHEDULES["HYPERLIQUID"], multiplier=D(1))
    assert (near.maker_bps, near.taker_bps) == (FEES.maker_bps, FEES.taker_bps)
    assert near.nearest_tier.startswith("HYPERLIQUID")
    assert fit_fees([], multiplier=D(1)) is None


# ---- the whole calibration ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def calibrated():
    w = world(seed=2, n_events=40_000)
    recording, orders = real_orders(w, queue=TRUE_QUEUE)
    stream = sorted(
        [*runtime_from_events(w.l2, ASSET, INSTRUMENT), *recording], key=lambda e: e.ts_init
    )
    cal = calibrate(stream, instrument=INSTRUMENT, fee_schedules=hf.BINANCE_USDM_USDT)
    return w, orders, stream, cal


def test_calibrated_settings_replay_the_recording_with_zero_divergence(calibrated) -> None:
    w, orders, stream, cal = calibrated
    assert cal.latency.model["model"] == "intp"
    assert cal.order is not None and cal.order.entry.q50 == LATENCY.entry_ns
    assert cal.feed["SIM:X"].q50 == 500_000  # the tape's feed latency
    assert cal.queue is not None and cal.queue.identified and cal.queue.mode == "fills"
    assert (cal.fees.maker_bps, cal.fees.taker_bps) == (FEES.maker_bps, FEES.taker_bps)
    tape = events_from_runtime(stream, ASSET, instrument=INSTRUMENT)
    kw = cal.backtest_kwargs(tape)
    rep = diverge(orders, tape, ASSET, latency=kw["latency"], queue=kw["queue"], fees=kw["fees"])
    assert rep.identical and rep.aggregate["fill_agreement"] == 1.0
    # settings the data does not support diverge: that is what the report is for
    off = diverge(orders, tape, ASSET, latency=kw["latency"], queue="front", fees=kw["fees"])
    assert not off.identical
    text = cal.report()
    assert "feed latency SIM:X" in text and "queue model:" in text and "fees: maker -1" in text


def test_calibration_round_trips_through_a_directory(calibrated, tmp_path) -> None:
    w, orders, stream, cal = calibrated
    paths = cal.save(tmp_path / "cal")
    assert {p.name for p in paths} == {"calibration.json", "latency.csv"}
    data = json.loads((tmp_path / "cal" / "calibration.json").read_text())
    assert data["schema"] == "vietquant.hft.calibration/1"
    assert data["config"]["latency"] == {"model": "intp", "table": "latency.csv"}
    assert data["config"]["queue"] == cal.queue.spec
    loaded = load_calibration(tmp_path / "cal" / "calibration.json")
    assert isinstance(loaded["latency"], IntpOrderLatency)
    assert loaded["latency"].entry(10 * SEC, None) == LATENCY.entry_ns
    rep = diverge(orders, w.l2, ASSET, **loaded)
    assert rep.identical
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="not a"):
        load_calibration(bad)


def test_without_orders_calibration_reports_feed_latency_and_an_unidentified_queue() -> None:
    w = world(seed=2, n_events=20_000)
    stream = runtime_from_events(w.l2, ASSET, INSTRUMENT)
    cal = calibrate(stream, instrument=INSTRUMENT, horizon_ns=4 * SEC, max_probes=60)
    assert cal.order is None and cal.latency.model["model"] == "feed"
    assert cal.queue is not None and not cal.queue.identified and cal.fees is None
    assert any("inferred" in n for n in cal.notes)  # the grid came from the data
    assert cal.backtest_kwargs(events_from_runtime(stream, ASSET))["queue"] is not None
    assert cal.feed["SIM:X"].n == len(stream)


def test_calibration_stages_report_to_diagnostics() -> None:
    diag.reset()
    diag.enable()
    try:
        w = world(seed=2, n_events=12_000)
        stream = runtime_from_events(w.l2, ASSET, INSTRUMENT)
        calibrate(stream, instrument=INSTRUMENT, horizon_ns=3 * SEC, max_probes=30)
        snap = diag.snapshot()
    finally:
        diag.disable()
        diag.reset()
    ops = {(t["component"], t["operation"]): t for t in snap["timings"]}
    for op in ("calibrate", "feed_latency", "queue_fit"):
        assert ops[("vietquant.hft.calibrate", op)]["calls"] >= 1
    assert ops[("vietquant.hft.engine", "run")]["calls"] > 10  # engine steps are timed
    assert ops[("vietquant.hft.engine", "run")]["layer"] == "engines"
    counters = {(c["component"], c["metric"]): c["value"] for c in snap["counters"]}
    assert counters[("vietquant.hft.engine", "events")] > 1000


# ---- command line ------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    add_hft_calib_parsers(root.add_subparsers(dest="hft_command", required=True))
    return root


@pytest.fixture(scope="module")
def recording_dir(tmp_path_factory):
    w = world(seed=2, n_events=20_000, horizon_ns=6 * SEC)
    recording, _ = real_orders(w, queue=TRUE_QUEUE)
    directory = tmp_path_factory.mktemp("rec")
    sink = JsonlSink(directory)
    for e in sorted(
        [*runtime_from_events(w.l2, ASSET, INSTRUMENT), *recording], key=lambda e: e.ts_init
    ):
        sink.write(e)
    sink.close()
    return directory


def test_cli_calibrate_prints_and_saves(recording_dir, tmp_path, capsys) -> None:
    out = tmp_path / "out"
    args = _parser().parse_args(
        ["calibrate", str(recording_dir), "--instrument", INSTRUMENT, "--venue", "binance-usdm"]
        + ["--out", str(out), "--horizon-ms", "6000"]
    )
    assert HANDLERS[args.hft_command](args) == 0
    text = capsys.readouterr().out
    assert "feed latency SIM:X" in text and "queue model:" in text and "nearest tier" in text
    assert (out / "calibration.json").is_file() and (out / "latency.csv").is_file()
    args = _parser().parse_args(["calibrate", str(recording_dir), "--no-queue", "--json"])
    assert HANDLERS[args.hft_command](args) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["queue"] is None and data["order_latency"]["entry"]["n"] > 20


def test_cli_divergence_reports_identity_and_a_perturbation(
    recording_dir, tmp_path, capsys
) -> None:
    out = tmp_path / "div.json"
    base = ["divergence", "--orders", str(recording_dir), "--tape", str(recording_dir)]
    base += ["--instrument", INSTRUMENT]
    args = _parser().parse_args(
        [*base, "--queue", json.dumps(TRUE_QUEUE), "--tifs", str(_tifs(tmp_path)), "--json"]
        + ["--out", str(out)]
    )
    assert HANDLERS[args.hft_command](args) == 0
    same = json.loads(out.read_text())
    assert same["identical"] is True and same["aggregate"]["orders"] > 100
    args = _parser().parse_args([*base, "--tifs", str(_tifs(tmp_path)), "--queue", "front"])
    assert HANDLERS[args.hft_command](args) == 0
    text = capsys.readouterr().out
    assert "[identical]" not in text and "only sim" in text
    args = _parser().parse_args([*base, "--entry-ns", "5000000", "--tifs", str(_tifs(tmp_path))])
    assert HANDLERS[args.hft_command](args) == 0
    assert "constant(entry=5000000ns" in capsys.readouterr().out


def _tifs(tmp_path):
    """The recording does not carry time in force; the takers of the world were IOC."""
    path = tmp_path / "tifs.json"
    if not path.exists():
        w = world(seed=2, n_events=20_000, horizon_ns=6 * SEC)
        path.write_text(json.dumps({i.client_order_id: i.tif for i in w.intents}))
    return path


@pytest.mark.parametrize(
    ("instrument", "flags", "bps"),
    [
        ("HNXDS:VN30F1M", [], "3"),  # no --instrument: the recorded fill says what traded
        ("HNXDS:41I1G4000", ["--instrument", "HNXDS:41I1G4000"], "3"),
        ("HNXDS:VN30F1M", ["--multiplier", "1"], "300000"),
    ],
)
def test_cli_calibrate_takes_the_multiplier_of_a_vn30_future(
    instrument, flags, bps, tmp_path, capsys
) -> None:
    """One contract at 1,300 points is 130,000,000 VND, so a fee of 39,000 VND is 3 bp."""
    events = [
        rt.QuoteTick(
            ts_event=k * SEC,
            ts_init=k * SEC,
            instrument=instrument,
            bid=Decimal("1299.9"),
            bid_size=Decimal(5),
            ask=Decimal("1300.0"),
            ask_size=Decimal(6 + k % 2),
        )
        for k in range(1, 20)
    ]
    events.append(
        rt.FillEvent(
            ts_event=5 * SEC,
            ts_init=5 * SEC,
            client_order_id="o1",
            instrument=instrument,
            side=Side.BUY,
            price=Decimal("1300.0"),
            quantity=Decimal(1),
            fee=Decimal(39_000),
            liquidity="taker",
        )
    )
    events.append(
        rt.OrderEvent(
            ts_event=5 * SEC,
            ts_init=5 * SEC,
            client_order_id="o1",
            instrument=instrument,
            state=rt.OrderState.FILLED,
            side=Side.BUY,
            quantity=Decimal(1),
            order_type="limit",
            price=Decimal("1300.0"),
            filled=Decimal(1),
        )
    )
    sink = JsonlSink(tmp_path / "rec")
    for event in sorted(events, key=lambda e: e.ts_init):
        sink.write(event)
    sink.close()
    args = _parser().parse_args(
        ["calibrate", str(tmp_path / "rec"), "--no-queue", "--json", *flags]
    )
    assert HANDLERS[args.hft_command](args) == 0
    assert Decimal(json.loads(capsys.readouterr().out)["fees"]["taker_bps"]) == Decimal(bps)


def test_the_feed_latency_report_shows_the_minimum_and_flags_a_clock_behind_the_venue() -> None:
    skewed = [
        *_market("X:Y", 200, -500_000, kind="quote"),
        *_market("X:Y", 200, -500_000, seed=1),
    ]
    asset = HftAsset(symbol="Y", tick_size=D(1), lot_size=D(1))
    cal = calibrate(skewed, asset, instrument="X:Y", queue=False)
    assert cal.feed["X:Y"].negative == 400 and cal.feed["X:Y"].max < 0
    text = cal.report()
    assert "feed latency X:Y: n=400 min=-0.500 ms" in text
    assert "NEGATIVE LAG: 400 events stamped after they arrived" in text
    assert any("local clock is behind the venue's" in n and "-0.500 ms" in n for n in cal.notes)
    sound = calibrate(
        [*_market("X:Y", 200, 500_000, kind="quote")], asset, instrument="X:Y", queue=False
    )
    assert "min=0.500 ms" in sound.report() and "NEGATIVE" not in sound.report()
    assert not any("behind the venue" in n for n in sound.notes)


def test_a_recording_without_orders_whose_clock_is_behind_still_accepts_orders() -> None:
    """The feed latency is the order latency when no order was recorded.  With the local clock
    50 ms behind it is negative, which as an entry latency would reject every order; the replay
    shows those events at their exchange stamp, so the latency is 0 and an order rests."""
    from vietquant.hft.data import synthetic_events
    from vietquant.hft.orders import Status

    asset, tape = synthetic_events(seed=2, duration_s=20, feed_latency_ns=0)
    behind = [e._replace(local_ts=max(e.exch_ts - 50_000_000, 0)) for e in tape]
    cal = calibrate(runtime_from_events(behind, asset, "SIM:X"), instrument="SIM:X", queue=False)
    assert cal.latency.model["model"] == "feed"
    bt = HftBacktest(behind, asset, **cal.backtest_kwargs(behind))
    bt.elapse(2 * SEC)
    bt.submit_buy_ticks(1, bt.depth.best_bid_tick, 1)
    bt.wait_order_response(1)
    assert bt.orders[1].status is Status.NEW
